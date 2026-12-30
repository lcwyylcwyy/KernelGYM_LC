import numpy as np
import torch
from tensordict import TensorDict
from verl import DataProto
from kernel.kernel_trainer import (
    partition_rollout_prompt_groups, slice_prompt_batch_dict, HardPromptQueueScheduler,
)


def output(a, b):
    flags = a + b
    return DataProto(
        batch=TensorDict({'input_ids': torch.zeros((len(flags), 1), dtype=torch.long),
                         'response_mask': torch.ones((len(flags), 1), dtype=torch.bool)},
                        batch_size=(len(flags),)),
        non_tensor_batch={'uid': np.array(['a'] * len(a) + ['b'] * len(b), dtype=object),
                          'reward_extra_info': np.array(flags, dtype=object)},
    )


def info(success=False, **kw):
    return dict(success=success, **kw)


def test_mixed_group_kept_when_other_problem_fails():
    batch = output([info(True)] + [info()] * 31, [info()] * 32)
    good, bad, rows = partition_rollout_prompt_groups(batch, ['a', 'b'], 32)
    assert good == [0] and bad == [1] and rows == list(range(32))


def test_two_good_groups_retained():
    flags = [info(True)] + [info()] * 31
    assert partition_rollout_prompt_groups(output(flags, flags), ['a', 'b'], 32) == ([0, 1], [], list(range(64)))


def test_all_correct_is_not_a_contrast_group():
    good, bad, rows = partition_rollout_prompt_groups(output([info(True)] * 32, [info()] * 32), ['a', 'b'], 32)
    assert good == [] and bad == [0, 1] and rows == []


def test_masked_correct_does_not_admit_group():
    flags = [info(True, infrastructure_failure=True)] + [info()] * 31
    assert partition_rollout_prompt_groups(output(flags, [info()] * 32), ['a', 'b'], 32)[0] == []


def test_stage_progress_remains_valid_without_final_correct():
    flags = [info(stage_correctness_eligible=True, stage_progress=.5)] + [info()] * 31
    good, bad, rows = partition_rollout_prompt_groups(output(flags, [info()] * 32), ['a', 'b'], 32, True)
    assert good == [0] and bad == [1] and len(rows) == 32


def test_incomplete_group_does_not_drop_other_complete_group():
    good = [info(True)] + [info()] * 31
    accepted, rejected, rows = partition_rollout_prompt_groups(output(good, [info()] * 31), ['a', 'b'], 32)
    assert accepted == [0] and rejected == [1] and len(rows) == 32


def test_split_input_contract_and_per_uuid_hard_queue():
    source = {'input_ids': torch.tensor([[1], [2]]),
              'extra_info': np.array([{'uuid': 'a'}, {'uuid': 'b'}], dtype=object)}
    a, b = (slice_prompt_batch_dict(source, [i]) for i in range(2))
    assert a['input_ids'].tolist() == [[1]] and b['extra_info'][0]['uuid'] == 'b'
    scheduler = HardPromptQueueScheduler(500, retry_hard_prompts=False)
    scheduler.defer(b, 1111, 0)
    scheduler.defer(b, 1111, 0)
    assert scheduler.hard_count == 1
    scheduler.add_fresh(a)
    assert scheduler.pop_next(1112)[0]['extra_info'][0]['uuid'] == 'a'


def test_original_filter_keeps_eight_per_admitted_problem():
    from verl_patch.trainer.code.filters.unified_filter import PPOBatchFilter, PPOFilterConfig
    filt = PPOBatchFilter(PPOFilterConfig(target_group_size=8, target_num_groups=4,
                                         require_clean_correct_mixed_groups=True))
    batch = output([info(True)] + [info()] * 31, [info(True)] + [info()] * 31)
    clean = torch.tensor([i['success'] for i in batch.non_tensor_batch['reward_extra_info']])
    selected, _ = filt.filter_batch({'rewards': clean.float(), 'response_mask': torch.ones((64, 1)),
                                     'clean_correct': clean}, batch.non_tensor_batch['uid'].tolist(),
                                    global_step=1111, return_indices=True)
    assert len(selected) == 16
    chosen = batch.select_idxs(selected)
    assert list(chosen.non_tensor_batch['uid']).count('a') == 8
    assert list(chosen.non_tensor_batch['uid']).count('b') == 8


def test_loader_cursor_survives_collection_batch_change():
    from torchdata.stateful_dataloader import StatefulDataLoader
    original = StatefulDataLoader(list(range(30)), batch_size=1)
    it = iter(original)
    for _ in range(7):
        next(it)
    state = original.state_dict()
    resumed = StatefulDataLoader(list(range(30)), batch_size=2)
    resumed.load_state_dict(state)
    assert next(iter(resumed)).tolist() == [7, 8]


def test_second_problem_can_survive_first_problem_failure():
    accepted, rejected, rows = partition_rollout_prompt_groups(
        output([info()] * 32, [info(True)] + [info()] * 31), ['a', 'b'], 32)
    assert accepted == [1] and rejected == [0] and rows == list(range(32, 64))


def test_buffer_accumulates_partial_groups_then_fills_exact_update():
    from types import SimpleNamespace
    from kernel.kernel_trainer import RayKernelTrainer
    trainer = RayKernelTrainer.__new__(RayKernelTrainer)
    trainer.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8)))
    def group(uid):
        x = output([info(True)] + [info()] * 7, [])
        x.non_tensor_batch['uid'][:] = uid
        return x
    a, b, c, d = (group(uid) for uid in 'abcd')
    buffer = trainer._save_to_buffer(None, a, False, a, True)
    combined, unused = trainer._load_from_buffer(DataProto.concat([b, c]), buffer, False)
    assert unused is None and len(combined.batch) == 24
    buffer = trainer._save_to_buffer(None, combined, False, combined, True)
    capacity = 4 - len(set(buffer.non_tensor_batch['uid']))
    assert capacity == 1
    final, unused = trainer._load_from_buffer(d, buffer, False)
    assert len(final.batch) == 32 and len(set(final.non_tensor_batch['uid'])) == 4
