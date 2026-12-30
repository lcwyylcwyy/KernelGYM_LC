import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from verl import DataProto
from kernel.staged_collection import collect_staged_prompts
from kernel.kernel_trainer import (
    RayKernelTrainer, HardPromptQueueScheduler, inspect_clean_correct_rollout_batch,
)


def test_independent16_then16_and_no_retry_after_admission():
    calls = []
    def generate(prompt, count, attempt):
        calls.append((prompt, count, attempt))
        return [attempt] * count
    results, stats = collect_staged_prompts(
        ['first16', 'needs32'], capacity=2, fetch_next=lambda: None,
        generate=generate, inspect=lambda out, p, n: (p == 'first16' or n == 32, {}),
        concat=lambda a, b: (a or []) + b, defer=lambda p: None, emit=lambda *a, **k: None)
    assert [r.candidates for r in results] == [16, 32]
    assert ('first16', 16, 2) not in calls
    assert stats == dict(prompts=2, admitted=2, archived=0, candidates=48,
                         accepted_at16=1, accepted_at32=1, attempts=3)


def test_rejected_prompt_replaced_before_slow_neighbor_finishes():
    slow_finished = threading.Event()
    refill_started = threading.Event()
    deferred = []
    def generate(p, count, attempt):
        if p == 'slow':
            assert refill_started.wait(2), 'Replacement was blocked by the slow neighbour'
            slow_finished.set()
        elif p == 'replacement':
            assert not slow_finished.is_set()
            refill_started.set()
        return [1] * count
    fresh = iter(['replacement'])
    results, stats = collect_staged_prompts(
        ['bad', 'slow'], capacity=2, fetch_next=lambda: next(fresh, None),
        generate=generate, inspect=lambda out, p, n: (p != 'bad', {}),
        concat=lambda a, b: (a or []) + b, defer=deferred.append, emit=lambda *a, **k: None)
    assert [r.prompt for r in results] == ['replacement', 'slow']
    assert deferred == ['bad'] and stats['candidates'] == 64


def test_fixed_slots_do_not_drop_slower_qualified_groups():
    active = 0
    maximum = 0
    lock = threading.Lock()
    def generate(p, count, attempt):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(active, maximum)
        time.sleep(.01 * (4 - p))
        with lock:
            active -= 1
        return [1] * count
    results, stats = collect_staged_prompts(
        [0, 1, 2, 3], capacity=4, fetch_next=lambda: (_ for _ in ()).throw(AssertionError('Overfetch')),
        generate=generate, inspect=lambda *args: (True, {}), concat=lambda a, b: (a or []) + b,
        defer=lambda p: None, emit=lambda *a, **k: None)
    assert maximum == 4 and active == 0
    assert [r.prompt for r in results] == [0, 1, 2, 3]
    assert stats['candidates'] == 64


def test_exhaustion_preserves_partial_results_and_archives_only_after32():
    deferred = []
    results, stats = collect_staged_prompts(
        ['good', 'bad'], capacity=2, fetch_next=lambda: None,
        generate=lambda p, n, a: [0] * n,
        inspect=lambda out, p, n: (p == 'good', {}), concat=lambda a, b: (a or []) + b,
        defer=deferred.append, emit=lambda *a, **k: None)
    assert [r.prompt for r in results] == ['good']
    assert deferred == ['bad'] and stats['candidates'] == 48


def test_unhandled_error_drains_other_prompt_before_propagating():
    done = threading.Event()
    def generate(p, n, a):
        if p == 'bad':
            time.sleep(.01)
            raise RuntimeError('RPC failure')
        time.sleep(.04)
        done.set()
        return [0] * n
    try:
        collect_staged_prompts(['bad', 'slow'], capacity=2, fetch_next=lambda: None,
            generate=generate, inspect=lambda *a: (True, {}), concat=lambda a, b: (a or []) + b,
            defer=lambda p: None, emit=lambda *a, **k: None)
    except RuntimeError as e:
        assert str(e) == 'RPC failure' and done.is_set()
    else:
        raise AssertionError('RPC failure was hidden')


def source(values):
    return dict(input_ids=torch.tensor(values).reshape(-1, 1),
                attention_mask=torch.ones((len(values), 1), dtype=torch.long),
                position_ids=torch.zeros((len(values), 1), dtype=torch.long),
                raw_prompt=np.array([[{'role': 'user', 'content': str(v)}] for v in values], dtype=object),
                raw_prompt_ids=np.array([[v] for v in values], dtype=object),
                extra_info=np.array([{'uuid': f'dataset-{v}'} for v in values], dtype=object),
                reward_model=np.array([{'ground_truth': f'reference-{v}'} for v in values], dtype=object),
                data_source=np.array(['kernel'] * len(values), dtype=object))


def test_real_trainer_collector_keeps_masks_uids_cursor_and_reward_contract():
    trainer = RayKernelTrainer.__new__(RayKernelTrainer)
    trainer.global_steps = 1121
    trainer._hard_prompt_scheduler = HardPromptQueueScheduler(500, retry_hard_prompts=False)
    calls = []
    lifecycle = []
    lock = threading.Lock()
    def generate(request):
        uid = request.non_tensor_batch['uid'][0]
        reference = request.non_tensor_batch['reward_model'][0]['ground_truth']
        count, attempt = request.meta_info['n'], request.meta_info['rollout_retry_attempt']
        with lock:
            calls.append((reference, count, attempt))
        flags = [False] * count
        if reference == 'reference-0':
            pass
        elif reference == 'reference-1':
            if attempt == 2:
                flags[0] = True
        else:
            flags[0] = True
        info = np.array([dict(success=v, infrastructure_failure=False) for v in flags], dtype=object)
        return DataProto(
            batch=TensorDict(dict(input_ids=torch.zeros((count, 2), dtype=torch.long),
                                 response_mask=torch.ones((count, 1), dtype=torch.bool),
                                 loss_mask=torch.ones(count, dtype=torch.long),
                                 sample_indices=torch.arange(count),
                                 token_level_scores=torch.tensor(flags).float().reshape(-1, 1)),
                            batch_size=(count,)),
            non_tensor_batch=dict(uid=np.array([uid] * count, dtype=object), reward_extra_info=info))
    trainer.async_rollout_manager = SimpleNamespace(
        generate_sequences=generate, set_keep_warm=lambda value: lifecycle.append(('keep_warm', value)),
        wake_up=lambda: lifecycle.append(('wake',)), sleep=lambda: lifecycle.append(('sleep',)))
    with tempfile.TemporaryDirectory() as directory:
        trainer.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8)), rejection_sampling=SimpleNamespace(
            staged_collection_trace=str(Path(directory) / 'trace.jsonl'),
            allow_stage_progress_mixed_groups=True))
        raw = source([0, 1, 2, 3])
        batch = DataProto.from_single_dict(raw)
        batch.non_tensor_batch['uid'] = np.array(['a', 'b', 'c', 'd'], dtype=object)
        gen = batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids', 'raw_prompt', 'uid'])
        for key in ('reward_model', 'data_source'):
            gen.non_tensor_batch[key] = batch.non_tensor_batch[key]
        cursor = iter([source([4, 5, 6, 7])])
        accepted, output, stats = trainer._collect_staged_prompt_groups(raw, batch, gen, cursor, 4)
        assert stats['prompts'] == 5 and stats['archived'] == 1 and stats['admitted'] == 4
        assert stats['accepted_at16'] == 3 and stats['accepted_at32'] == 1
        assert stats['candidates'] == 112
        assert trainer._hard_prompt_scheduler.hard_count == 1
        pending, _, hard = trainer._hard_prompt_scheduler.pop_next(1122)
        assert pending['input_ids'].reshape(-1).tolist() == [5, 6, 7] and not hard
        assert list(accepted.non_tensor_batch['uid'])[1:] == ['b', 'c', 'd']
        uid_to_index = {uid: i for i, uid in enumerate(accepted.non_tensor_batch['uid'])}
        aligned = accepted.select_idxs(np.array([uid_to_index[uid] for uid in output.non_tensor_batch['uid']]))
        assert len(aligned.batch) == len(output.batch) == 80
        assert list(aligned.non_tensor_batch['uid']) == list(output.non_tensor_batch['uid'])
        assert torch.all(output.batch['loss_mask'] == 1)
        assert output.batch['sample_indices'].tolist() == list(range(80))
        from verl_patch.trainer.code.filters import PPOBatchFilter, PPOFilterConfig
        filt = PPOBatchFilter(PPOFilterConfig(target_group_size=8, target_num_groups=4,
            require_clean_correct_mixed_groups=True, allow_stage_progress_mixed_groups=True))
        selected, _ = filt.filter_batch(
            {'rewards': output.batch['token_level_scores'].sum(-1),
             'response_mask': output.batch['response_mask'],
             'clean_correct': torch.tensor([i['success'] for i in output.non_tensor_batch['reward_extra_info']]),
             'stage_progress': torch.zeros(len(output.batch)),
             'stage_reward_eligible': torch.zeros(len(output.batch), dtype=torch.bool)},
            list(output.non_tensor_batch['uid']), global_step=1121, return_indices=True)
        assert len(selected) == 32
        final_uids = list(output.select_idxs(selected).non_tensor_batch['uid'])
        assert all(final_uids.count(uid) == 8 for uid in uid_to_index)
        for uid in uid_to_index:
            indices = np.where(output.non_tensor_batch['uid'] == uid)[0]
            count = len(indices)
            good, _ = inspect_clean_correct_rollout_batch(output.select_idxs(indices), [uid], count, True)
            assert good and count in (16, 32)
        assert lifecycle == [('keep_warm', True), ('wake',), ('keep_warm', False), ('sleep',)]
        events = [json.loads(l) for l in (Path(directory) / 'trace.jsonl').read_text().splitlines()]
        assert all(e['policy_step'] == 1121 and e['dataset_key'] for e in events)


def test_loader_cursor_survives_two_to_four_prompt_change():
    from torchdata.stateful_dataloader import StatefulDataLoader
    original = StatefulDataLoader(list(range(100)), batch_size=2)
    iterator = iter(original)
    for _ in range(7):
        next(iterator)
    resumed = StatefulDataLoader(list(range(100)), batch_size=4)
    resumed.load_state_dict(original.state_dict())
    assert next(iter(resumed)).tolist() == [14, 15, 16, 17]
