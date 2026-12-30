import numpy as np
import pytest
import torch
from types import SimpleNamespace
from tensordict import TensorDict
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from kernel.kernel_trainer import (
    HARD_PROMPT_QUEUE_STATE_FILE,
    HardPromptQueueScheduler,
    RayKernelTrainer,
    compute_advantage,
    compute_multi_turn_advantage,
    inspect_clean_correct_rollout_batch,
    repeat_batch_for_rollout_attempts,
    resolve_rollout_collection_batch_size,
    resolve_rollout_retry_schedule,
    should_defer_all_unsolved_before_final_retry,
)


def test_rollout_collection_batch_size_can_be_smaller_than_update_batch():
    data_config = SimpleNamespace(train_batch_size=2)
    data_config.get = lambda key, default=None: (
        1 if key == "gen_batch_size" else default
    )

    assert resolve_rollout_collection_batch_size(data_config) == 1


def test_rollout_collection_batch_size_defaults_to_update_batch():
    data_config = SimpleNamespace(train_batch_size=2)
    data_config.get = lambda _key, default=None: default

    assert resolve_rollout_collection_batch_size(data_config) == 2


def test_rollout_collection_batch_size_rejects_zero():
    data_config = SimpleNamespace(train_batch_size=2)
    data_config.get = lambda key, default=None: (
        0 if key == "gen_batch_size" else default
    )

    with pytest.raises(ValueError, match="gen_batch_size must be positive"):
        resolve_rollout_collection_batch_size(data_config)


def test_linear_collection_buffers_first_group_then_combines_second_group():
    trainer = RayKernelTrainer.__new__(RayKernelTrainer)
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(n=8),
        )
    )
    first = _rollout_batch(["p0"] * 8, [False] * 7 + [True])
    second = _rollout_batch(["p1"] * 8, [False] * 7 + [True])

    buffered = trainer._save_to_buffer(
        buffer_batch=None,
        batch=first,
        disable_buffer=False,
        multi_turn_batch=None,
        use_multi_turn=False,
    )
    combined, remaining = trainer._load_from_buffer(
        batch=second,
        buffer_batch=buffered,
        disable_buffer=False,
    )

    assert remaining is None
    assert len(combined.batch) == 16
    assert combined.non_tensor_batch["uid"].tolist() == ["p0"] * 8 + ["p1"] * 8


def _rollout_batch(uids, success_flags):
    size = len(uids)
    return DataProto(
        batch=TensorDict(
            {"input_ids": torch.zeros((size, 1), dtype=torch.long)},
            batch_size=(size,),
        ),
        non_tensor_batch={
            "uid": np.asarray(uids, dtype=object),
            "reward_extra_info": np.asarray(
                [{"success": success} for success in success_flags],
                dtype=object,
            ),
        },
    )


def _queue_batch(name, problem_uuid=None):
    return {
        "name": name,
        "extra_info": np.asarray([{"uuid": problem_uuid or name}], dtype=object),
    }


def test_non_success_positive_advantage_is_clamped_after_rloo():
    data = DataProto(
        batch=TensorDict(
            {
                "token_level_rewards": torch.tensor([[1.0], [0.0], [-1.0], [-1.0]]),
                "response_mask": torch.ones((4, 1), dtype=torch.bool),
            },
            batch_size=(4,),
        ),
        non_tensor_batch={
            "uid": np.asarray(["p0"] * 4, dtype=object),
            "reward_extra_info": np.asarray(
                [
                    {"success": True},
                    {"success": False},
                    {"success": False},
                    {"success": False},
                ],
                dtype=object,
            ),
        },
    )

    result = compute_advantage(
        data,
        adv_estimator="rloo",
        clamp_non_success_positive_advantages=True,
    )

    assert result.batch["advantages"][0, 0] > 0
    assert result.batch["advantages"][1, 0] == 0
    assert torch.all(result.batch["advantages"][2:] < 0)
    assert result.meta_info["non_success_positive_advantages_clamped"] == 1


def test_non_success_positive_advantage_is_clamped_after_single_turn_trloo():
    data = DataProto(
        batch=TensorDict(
            {
                "token_level_rewards": torch.tensor([[1.0], [0.0], [-1.0], [-1.0]]),
                "response_mask": torch.ones((4, 1), dtype=torch.bool),
                "loss_mask": torch.ones(4, dtype=torch.bool),
                "turn_indices": torch.zeros(4, dtype=torch.long),
            },
            batch_size=(4,),
        ),
        non_tensor_batch={
            "uid": np.asarray(["p0"] * 4, dtype=object),
            "reward_extra_info": np.asarray(
                [
                    {"success": True},
                    {"success": False},
                    {"success": False},
                    {"success": False},
                ],
                dtype=object,
            ),
        },
    )

    result = compute_multi_turn_advantage(
        data,
        max_turns=1,
        adv_estimator="trloo",
        clamp_non_success_positive_advantages=True,
    )

    assert result.batch["advantages"][0, 0] > 0
    assert result.batch["advantages"][1, 0] == 0
    assert torch.all(result.batch["advantages"][2:] < 0)
    assert result.meta_info["non_success_positive_advantages_clamped"] == 1


def test_retries_complete_failure_only_group():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 8, [False] * 8),
        ["p0"],
        8,
    )

    assert ready is False
    assert stats["incomplete_prompts"] == 0
    assert stats["unsolved_prompts"] == 1


def test_accepts_stage_progress_contrast_without_clean_correct_when_enabled():
    batch = _rollout_batch(["p0"] * 4, [False] * 4)
    batch.non_tensor_batch["reward_extra_info"] = np.asarray(
        [
            {
                "success": False,
                "stage_progress": progress,
                "stage_correctness_eligible": eligible,
            }
            for progress, eligible in (
                (0.0, False),
                (0.25, True),
                (0.50, True),
                (0.50, True),
            )
        ],
        dtype=object,
    )

    ready, stats = inspect_clean_correct_rollout_batch(
        batch,
        ["p0"],
        4,
        allow_stage_progress_mixed_groups=True,
    )

    assert ready is True
    assert stats["unsolved_prompts"] == 1
    assert stats["stage_progress_mixed_prompts"] == 1
    assert stats["admissible_prompts"] == 1


def test_rejects_flat_stage_progress_group_without_clean_correct():
    batch = _rollout_batch(["p0"] * 4, [False] * 4)
    batch.non_tensor_batch["reward_extra_info"] = np.asarray(
        [
            {
                "success": False,
                "stage_progress": 0.5,
                "stage_correctness_eligible": True,
            }
            for _ in range(4)
        ],
        dtype=object,
    )

    ready, stats = inspect_clean_correct_rollout_batch(
        batch,
        ["p0"],
        4,
        allow_stage_progress_mixed_groups=True,
    )

    assert ready is False
    assert stats["stage_progress_mixed_prompts"] == 0
    assert stats["admissible_prompts"] == 0


def test_missing_stage_metadata_is_zero_progress_not_protocol_error():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 4, [False] * 4),
        ["p0"],
        4,
        allow_stage_progress_mixed_groups=True,
    )

    assert ready is False
    assert stats["stage_metadata_missing_samples"] == 4
    assert stats["stage_progress_mixed_prompts"] == 0


def test_missing_stage_metadata_can_be_a_negative_in_stage_progress_contrast():
    batch = _rollout_batch(["p0"] * 4, [False] * 4)
    batch.non_tensor_batch["reward_extra_info"] = np.asarray(
        [
            {"success": False},
            {
                "success": False,
                "stage_progress": 0.5,
                "stage_correctness_eligible": True,
            },
            {
                "success": False,
                "stage_progress": 0.5,
                "stage_correctness_eligible": True,
            },
            {
                "success": False,
                "stage_progress": 0.5,
                "stage_correctness_eligible": True,
            },
        ],
        dtype=object,
    )

    ready, stats = inspect_clean_correct_rollout_batch(
        batch,
        ["p0"],
        4,
        allow_stage_progress_mixed_groups=True,
    )

    assert ready is True
    assert stats["stage_metadata_missing_samples"] == 1
    assert stats["stage_progress_mixed_prompts"] == 1


def test_accepts_complete_group_with_clean_success():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 8, [False] * 7 + [True]),
        ["p0"],
        8,
    )

    assert ready is True
    assert stats["clean_correct_samples"] == 1


def test_retries_complete_all_clean_group():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 8, [True] * 8),
        ["p0"],
        8,
    )

    assert ready is False
    assert stats["all_clean_prompts"] == 1


def test_accepts_clean_success_accumulated_across_retry_batches():
    first = _rollout_batch(["p0"] * 16, [False] * 16)
    second = _rollout_batch(["p0"] * 16, [False] * 15 + [True])
    accumulated = DataProto.concat([first, second])

    ready, stats = inspect_clean_correct_rollout_batch(
        accumulated,
        ["p0"],
        32,
    )

    assert ready is True
    assert stats["output_samples"] == 32
    assert stats["clean_correct_samples"] == 1


def test_defers_all_unsolved_before_final_retry():
    _, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 32, [False] * 32),
        ["p0"],
        32,
    )

    assert should_defer_all_unsolved_before_final_retry(
        retry_stats=stats,
        expected_prompt_count=1,
        rollout_attempt=2,
        max_retry_batches=3,
        enabled=True,
    )


def test_keeps_all_clean_group_for_final_negative_search():
    _, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 32, [True] * 32),
        ["p0"],
        32,
    )

    assert not should_defer_all_unsolved_before_final_retry(
        retry_stats=stats,
        expected_prompt_count=1,
        rollout_attempt=2,
        max_retry_batches=3,
        enabled=True,
    )


def test_keeps_incomplete_unsolved_group_for_final_retry():
    _, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 31, [False] * 31),
        ["p0"],
        32,
    )

    assert not should_defer_all_unsolved_before_final_retry(
        retry_stats=stats,
        expected_prompt_count=1,
        rollout_attempt=2,
        max_retry_batches=3,
        enabled=True,
    )


def test_resolves_adaptive_retry_candidate_schedule():
    schedule = resolve_rollout_retry_schedule(
        configured_samples_per_prompt=64,
        target_group_size=8,
        retry_enabled=True,
        max_retry_batches=3,
        configured_schedule=[16, 16, 32],
    )

    assert schedule == (16, 16, 32)


def test_rejects_retry_schedule_with_wrong_total():
    with pytest.raises(ValueError, match="must sum"):
        resolve_rollout_retry_schedule(
            configured_samples_per_prompt=64,
            target_group_size=8,
            retry_enabled=True,
            max_retry_batches=3,
            configured_schedule=[16, 16, 16],
        )


def test_repeats_prompt_rows_in_attempt_major_order():
    prompts = _rollout_batch(["p0", "p1"], [False, False])

    repeated = repeat_batch_for_rollout_attempts(
        prompts,
        samples_per_attempt=[2, 3],
        max_turns=1,
    )

    assert repeated.non_tensor_batch["uid"].tolist() == [
        "p0",
        "p0",
        "p1",
        "p1",
        "p0",
        "p0",
        "p0",
        "p1",
        "p1",
        "p1",
    ]


def test_retries_partial_group_even_when_it_contains_success():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(["p0"] * 7, [False] * 6 + [True]),
        ["p0"],
        8,
    )

    assert ready is False
    assert stats["incomplete_prompts"] == 1
    assert stats["unsolved_prompts"] == 0


def test_requires_clean_success_for_every_prompt_in_batch():
    ready, stats = inspect_clean_correct_rollout_batch(
        _rollout_batch(
            ["p0"] * 2 + ["p1"] * 2,
            [False, True, False, False],
        ),
        ["p0", "p1"],
        2,
    )

    assert ready is False
    assert stats["incomplete_prompts"] == 0
    assert stats["unsolved_prompts"] == 1


def test_rejects_missing_success_metadata():
    batch = _rollout_batch(["p0"], [False])
    batch.non_tensor_batch["reward_extra_info"] = np.asarray([{}], dtype=object)

    with pytest.raises(ValueError, match="success"):
        inspect_clean_correct_rollout_batch(batch, ["p0"], 1)


def test_hard_prompt_queue_retries_after_effective_step_interval():
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    hard_batch = _queue_batch("hard")
    scheduler.add_fresh(hard_batch)

    selected, deferral_count, is_hard_retry = scheduler.pop_next(1103)
    assert selected is hard_batch
    assert deferral_count == 0
    assert is_hard_retry is False

    deferred = scheduler.defer(selected, 1103, deferral_count)
    assert deferred.retry_after_step == 1153
    assert deferred.deferral_count == 1

    scheduler.add_fresh(_queue_batch("fresh"))
    selected, _, is_hard_retry = scheduler.pop_next(1152)
    assert selected["name"] == "fresh"
    assert is_hard_retry is False

    scheduler.add_fresh(_queue_batch("newer"))
    selected, deferral_count, is_hard_retry = scheduler.pop_next(1153)
    assert selected is hard_batch
    assert deferral_count == 1
    assert is_hard_retry is True

    selected, _, is_hard_retry = scheduler.pop_next(1153)
    assert selected["name"] == "newer"
    assert is_hard_retry is False


def test_hard_prompt_queue_limits_hard_attempts_per_effective_step():
    scheduler = HardPromptQueueScheduler(
        retry_interval_steps=50,
        max_hard_attempts_per_effective_step=1,
    )
    scheduler.defer(_queue_batch("hard-1"), 10, 0)
    scheduler.defer(_queue_batch("hard-2"), 10, 0)
    scheduler.add_fresh(_queue_batch("fresh"))

    selected, _, is_hard_retry = scheduler.pop_next(60)
    assert selected["name"] == "hard-1"
    assert is_hard_retry is True
    assert scheduler.hard_attempt_count(60) == 1

    selected, _, is_hard_retry = scheduler.pop_next(60)
    assert selected["name"] == "fresh"
    assert is_hard_retry is False

    scheduler.add_fresh(_queue_batch("newer"))
    selected, _, is_hard_retry = scheduler.pop_next(61)
    assert selected["name"] == "hard-2"
    assert is_hard_retry is True
    assert scheduler.hard_attempt_count(61) == 1


def test_hard_prompt_queue_rejects_nonpositive_hard_attempt_cap():
    with pytest.raises(ValueError, match="attempts per effective step"):
        HardPromptQueueScheduler(
            retry_interval_steps=50,
            max_hard_attempts_per_effective_step=0,
        )


def test_hard_prompt_archive_only_always_uses_fresh():
    scheduler = HardPromptQueueScheduler(
        retry_interval_steps=50,
        retry_hard_prompts=False,
    )
    scheduler.defer(_queue_batch("hard"), 10, 0)
    scheduler.add_fresh(_queue_batch("fresh"))

    selected, _, is_hard_retry = scheduler.pop_next(1000)
    assert selected["name"] == "fresh"
    assert is_hard_retry is False
    assert scheduler.hard_count == 1


def test_hard_prompt_queue_deduplicates_by_dataset_uuid():
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    first = scheduler.defer(_queue_batch("first", "same-uuid"), 10, 0)
    second = scheduler.defer(_queue_batch("duplicate", "same-uuid"), 20, 2)

    assert scheduler.hard_count == 1
    assert second is first
    assert second.retry_after_step == 60
    assert second.deferral_count == 3


def test_hard_prompt_redeferral_increments_count_and_deadline():
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    batch = _queue_batch("hard")
    first = scheduler.defer(batch, 1103, previous_deferral_count=0)
    selected, deferral_count, is_hard_retry = scheduler.pop_next(1153)
    second = scheduler.defer(selected, 1153, deferral_count)

    assert is_hard_retry is True
    assert first.deferral_count == 1
    assert second.deferral_count == 2
    assert second.retry_after_step == 1203


def test_hard_prompt_queue_rejects_nonpositive_interval():
    with pytest.raises(ValueError, match="must be positive"):
        HardPromptQueueScheduler(retry_interval_steps=0)


def test_hard_prompt_queue_state_round_trip_preserves_order_and_deadlines(tmp_path):
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    first_hard = _queue_batch("hard-1")
    first_hard["input_ids"] = torch.tensor([[1, 2]])
    second_hard = _queue_batch("hard-2")
    second_hard["input_ids"] = torch.tensor([[3, 4]])
    scheduler.defer(first_hard, 1103, previous_deferral_count=0)
    scheduler.defer(second_hard, 1104, previous_deferral_count=1)
    scheduler.add_fresh(_queue_batch("fresh-1"))
    scheduler.add_fresh(_queue_batch("fresh-2"))

    state_path = tmp_path / "hard_prompt_queue.pt"
    scheduler.save(str(state_path), global_step=1125)

    restored = HardPromptQueueScheduler(retry_interval_steps=50)
    restored.load(str(state_path), expected_global_step=1125)

    assert restored.hard_count == 2
    assert restored.pending_fresh_count == 2
    selected, deferral_count, is_hard_retry = restored.pop_next(1153)
    assert selected["name"] == "hard-1"
    assert torch.equal(selected["input_ids"], torch.tensor([[1, 2]]))
    assert deferral_count == 1
    assert is_hard_retry is True
    selected, deferral_count, is_hard_retry = restored.pop_next(1154)
    assert selected["name"] == "hard-2"
    assert deferral_count == 2
    assert is_hard_retry is True
    selected, deferral_count, is_hard_retry = restored.pop_next(1154)
    assert selected["name"] == "fresh-1"
    assert deferral_count == 0
    assert is_hard_retry is False
    selected, _, _ = restored.pop_next(1154)
    assert selected["name"] == "fresh-2"


def test_hard_prompt_queue_state_rejects_step_mismatch(tmp_path):
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    state_path = tmp_path / "hard_prompt_queue.pt"
    scheduler.save(str(state_path), global_step=1300)

    restored = HardPromptQueueScheduler(retry_interval_steps=50)
    with pytest.raises(ValueError, match="checkpoint step mismatch"):
        restored.load(str(state_path), expected_global_step=1301)


def test_hard_prompt_queue_state_rejects_retry_interval_mismatch(tmp_path):
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    state_path = tmp_path / "hard_prompt_queue.pt"
    scheduler.save(str(state_path), global_step=1300)

    restored = HardPromptQueueScheduler(retry_interval_steps=25)
    with pytest.raises(ValueError, match="retry interval mismatch"):
        restored.load(str(state_path), expected_global_step=1300)


def test_hard_prompt_queue_migrates_retry_interval_and_deadlines(tmp_path):
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    scheduler.defer(_queue_batch("hard"), 1300, 0)
    scheduler.add_fresh(_queue_batch("fresh"))
    selected, _, is_hard_retry = scheduler.pop_next(1350)
    assert selected["name"] == "hard"
    assert is_hard_retry is True
    scheduler.defer(selected, 1350, 1)

    state_path = tmp_path / "hard_prompt_queue.pt"
    scheduler.save(str(state_path), global_step=1350)

    restored = HardPromptQueueScheduler(
        retry_interval_steps=500,
        max_hard_attempts_per_effective_step=1,
        migrate_retry_interval_on_load=True,
    )
    restored.load(str(state_path), expected_global_step=1350)

    assert restored.last_retry_interval_migration == (50, 500)
    assert restored.hard_attempt_count(1350) == 1
    selected, _, is_hard_retry = restored.pop_next(1849)
    assert selected["name"] == "fresh"
    assert is_hard_retry is False
    restored.add_fresh(_queue_batch("newer"))
    selected, deferral_count, is_hard_retry = restored.pop_next(1850)
    assert selected["name"] == "hard"
    assert deferral_count == 2
    assert is_hard_retry is True


def test_hard_prompt_queue_round_trip_preserves_effective_step_budget(tmp_path):
    scheduler = HardPromptQueueScheduler(retry_interval_steps=50)
    scheduler.defer(_queue_batch("hard-1"), 10, 0)
    scheduler.defer(_queue_batch("hard-2"), 10, 0)
    scheduler.add_fresh(_queue_batch("fresh"))
    selected, _, is_hard_retry = scheduler.pop_next(60)
    assert selected["name"] == "hard-1"
    assert is_hard_retry is True

    state_path = tmp_path / "hard_prompt_queue.pt"
    scheduler.save(str(state_path), global_step=60)
    restored = HardPromptQueueScheduler(retry_interval_steps=50)
    restored.load(str(state_path), expected_global_step=60)

    selected, _, is_hard_retry = restored.pop_next(60)
    assert selected["name"] == "fresh"
    assert is_hard_retry is False


def test_trainer_checkpoint_round_trip_restores_hard_and_pending_queues(
    tmp_path, monkeypatch
):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_path = checkpoint_dir / "global_step_1300"

    def config():
        return SimpleNamespace(
            trainer=SimpleNamespace(
                default_local_dir=str(checkpoint_dir),
                default_hdfs_dir=None,
                resume_mode="resume_path",
                resume_from_path=str(checkpoint_path),
            ),
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(mode="async_vllm")
            ),
        )

    def fake_parent_save(self):
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        torch.save({}, checkpoint_path / "data.pt")
        (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("1300")

    def fake_parent_load(self):
        self.global_steps = 1300

    monkeypatch.setattr(RayPPOTrainer, "_save_checkpoint", fake_parent_save)
    monkeypatch.setattr(RayPPOTrainer, "_load_checkpoint", fake_parent_load)

    trainer = RayKernelTrainer.__new__(RayKernelTrainer)
    trainer.config = config()
    trainer.global_steps = 1300
    trainer.train_dataloader = object()
    trainer._hard_prompt_scheduler = HardPromptQueueScheduler(50)
    trainer._hard_prompt_scheduler.defer(
        _queue_batch("hard"), global_step=1300, previous_deferral_count=0
    )
    trainer._hard_prompt_scheduler.add_fresh(_queue_batch("pending"))

    trainer._save_checkpoint()

    queue_state_path = checkpoint_path / HARD_PROMPT_QUEUE_STATE_FILE
    assert queue_state_path.is_file()

    restored = RayKernelTrainer.__new__(RayKernelTrainer)
    restored.config = config()
    restored.train_dataloader = object()
    restored._hard_prompt_scheduler = HardPromptQueueScheduler(50)
    restored._load_checkpoint()

    assert restored._hard_prompt_scheduler.hard_count == 1
    assert restored._hard_prompt_scheduler.pending_fresh_count == 1
    selected, deferral_count, is_hard_retry = restored._hard_prompt_scheduler.pop_next(
        1350
    )
    assert selected["name"] == "hard"
    assert deferral_count == 1
    assert is_hard_retry is True
    selected, deferral_count, is_hard_retry = restored._hard_prompt_scheduler.pop_next(
        1350
    )
    assert selected["name"] == "pending"
    assert deferral_count == 0
    assert is_hard_retry is False
