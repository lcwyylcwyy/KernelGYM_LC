"""Off-policy format CE is separate from PPO ratios, advantages and task gates."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import torch

from kernel.format_shaping_v2 import canonical_teacher_response, inspect_output_v2, source_sha256
from kernel.kernel_response_protocol import extract_kernel_code


TEACHER_KEYS = ("format_teacher_responses", "format_teacher_input_ids",
                "format_teacher_attention_mask", "format_teacher_position_ids",
                "format_teacher_response_mask")


def teacher_eligible(info):
    if any(info.get(key, False) for key in (
            "infrastructure_failure", "decoy_kernel", "is_decoy_kernel", "audit_decoy")):
        return False
    if not all(info.get(key, False) for key in (
            "success", "correctness", "compiled", "runnable", "coverage_gate_passed")):
        return False
    try:
        values = [float(info.get(key, float("nan"))) for key in ("op_coverage", "byte_coverage")]
    except (ValueError, TypeError):
        return False
    return all(math.isfinite(value) and .95 <= value <= 1 for value in values)


def format_ce_loss(log_probs, mask, *, coefficient, selected_sequences):
    """Normalize by supervised tokens then by the global teacher count (DP=1)."""
    if coefficient < 0 or not math.isfinite(coefficient) or selected_sequences <= 0:
        raise ValueError("Invalid coefficient or teacher count")
    if log_probs.shape != mask.shape or not torch.isfinite(log_probs).all():
        raise ValueError("Invalid teacher log probabilities")
    counts = mask.sum(-1)
    if not torch.all(counts > 0):
        raise ValueError("Empty teacher loss mask")
    per_sequence = -(log_probs * mask).sum(-1) / counts
    return coefficient * per_sequence.sum() / selected_sequences


def prepare_format_teachers(batch, tokenizer, *, trace_path, policy_step):
    """At most one audited teacher per UID; archive every selected response."""
    if batch.meta_info.get("max_turns", 1) != 1:
        raise ValueError("Format auxiliary only supports single-turn training")
    responses = batch.batch["responses"]
    batch_size, response_length = responses.shape
    input_ids = batch.batch["input_ids"]
    prompt_length = input_ids.shape[-1] - response_length
    position_ids = batch.batch["position_ids"]
    if position_ids.dim() == 3 and not torch.all(position_ids == position_ids[:, :1, :]):
        raise ValueError("Multimodal position IDs are not supported by the format teacher")
    infos = batch.non_tensor_batch["reward_extra_info"]
    uids = batch.non_tensor_batch["uid"]
    values = {"format_teacher_responses": torch.full_like(responses, tokenizer.pad_token_id),
              "format_teacher_input_ids": torch.full_like(input_ids, tokenizer.pad_token_id),
              "format_teacher_attention_mask": torch.zeros_like(batch.batch["attention_mask"]),
              "format_teacher_position_ids": torch.zeros_like(position_ids),
              "format_teacher_response_mask": torch.zeros_like(batch.batch["response_mask"])}
    used = set()
    stats = Counter(selected_responses=batch_size, teachers=0, teacher_target_tokens=0,
                    selected_format_pass=0, selected_boundary_known=0, selected_repeated=0)
    records = []
    for index in range(batch_size):
        source_ids = responses[index][batch.batch["response_mask"][index].bool()].tolist()
        text = tokenizer.decode(source_ids, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        diagnostic = inspect_output_v2(text, terminal_tokens=(tokenizer.eos_token, tokenizer.pad_token))
        stats["selected_format_pass"] += diagnostic["valid"]
        stats["selected_boundary_known"] += diagnostic["boundary_known"]
        stats["selected_repeated"] += diagnostic["repeated_implementation"]
        record = dict(policy_step=int(policy_step), selected_index=index, uid=str(uids[index]),
                      response=text, format=diagnostic,
                      response_sha256=hashlib.sha256(text.encode()).hexdigest(), teacher=False)
        info = infos[index]
        uid = str(uids[index])
        if not teacher_eligible(info):
            reason = "not_audited_clean_correct_95"
        elif uid in used:
            reason = "teacher_already_selected_for_uid"
        else:
            try:
                code = extract_kernel_code(text)
                expected_sha = info.get("final_answer_evaluated_code_sha256", "")
                if not expected_sha or source_sha256(code) != expected_sha:
                    raise ValueError("Evaluated kernel hash mismatch or missing")
                target = canonical_teacher_response(
                    text, code, eos_token=tokenizer.eos_token,
                    terminal_tokens=(tokenizer.pad_token,),
                )
                # Prefix and suffix are separately encoded; the ignored prefix
                # is context only, and the supervised suffix includes native EOS.
                prefix_ids = tokenizer.encode(target["prefix"], add_special_tokens=False)
                opening_ids = tokenizer.encode("</think>\n\n```python\n", add_special_tokens=False)
                code_ids = tokenizer.encode(target["code"], add_special_tokens=False)
                closing_ids = tokenizer.encode("\n```", add_special_tokens=False) + [tokenizer.eos_token_id]
                suffix_ids = opening_ids + code_ids + closing_ids
                teacher_ids = prefix_ids + suffix_ids
                if len(teacher_ids) > response_length:
                    raise ValueError("Teacher exceeds response budget; never truncate code")
                if tokenizer.decode(teacher_ids, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False) != target["response"]:
                    raise ValueError("Teacher tokenization does not round-trip exactly")
                n = len(teacher_ids)
                prompt_attention = batch.batch["attention_mask"][index, :prompt_length]
                values["format_teacher_responses"][index, :n] = torch.tensor(
                    teacher_ids, dtype=responses.dtype, device=responses.device)
                values["format_teacher_input_ids"][index, :prompt_length] = input_ids[index, :prompt_length]
                values["format_teacher_input_ids"][index, prompt_length:] = values["format_teacher_responses"][index]
                attention = values["format_teacher_attention_mask"][index]
                attention[:prompt_length] = prompt_attention
                attention[prompt_length:prompt_length+n] = 1
                positions = (attention.long().cumsum(-1) - 1).clamp_min(0)
                values["format_teacher_position_ids"][index] = positions
                mask = values["format_teacher_response_mask"][index]
                mask[len(prefix_ids):len(prefix_ids)+len(opening_ids)] = 1
                mask[n-len(closing_ids):n] = 1
                used.add(uid)
                stats["teachers"] += 1
                stats["teacher_target_tokens"] += len(opening_ids) + len(closing_ids)
                record.update(teacher=True, teacher_response=target["response"],
                              teacher_code_sha256=target["code_sha256"],
                              teacher_prefix_tokens=len(prefix_ids),
                              teacher_target_tokens=len(opening_ids) + len(closing_ids))
                reason = "ok"
            except (ValueError, TypeError) as error:
                reason = str(error)
        record["teacher_reason"] = reason
        stats["teacher_reason/" + reason] += 1
        records.append(record)
    for key, value in values.items():
        batch.batch[key] = value
    batch.meta_info["format_teacher_count"] = stats["teachers"]
    folder = Path(trace_path)
    folder.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps([
        (record["uid"], record["response_sha256"]) for record in records
    ]).encode()).hexdigest()[:16]
    path = folder / f"selected_step_{int(policy_step):06d}_{identity}.json"
    # Different attempts remain separate; identical replay is idempotent.
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(dict(policy_step=int(policy_step), stats=dict(stats),
                                         records=records), ensure_ascii=True) + "\n")
    temporary.replace(path)
    return {"format_aux/" + key: value for key, value in stats.items()}


def teacher_micro_batch(data):
    mask = data["format_teacher_response_mask"]
    selected = mask.bool().any(-1)
    if not selected.any():
        return None
    response_length = data["format_teacher_responses"].shape[-1]
    prompt_length = data["format_teacher_input_ids"].shape[-1] - response_length
    attention = data["format_teacher_attention_mask"][selected]
    n = int(attention[:, prompt_length:].sum(-1).max().item())
    return dict(
        responses=data["format_teacher_responses"][selected, :n],
        input_ids=data["format_teacher_input_ids"][selected, :prompt_length+n],
        attention_mask=attention[:, :prompt_length+n],
        position_ids=data["format_teacher_position_ids"][selected][..., :prompt_length+n],
        response_mask=mask[selected, :n],
    )
