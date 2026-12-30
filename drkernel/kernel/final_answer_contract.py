"""Single final Python answer, with native reasoning kept outside the contract."""

import ast
import hashlib
import io
import re
import tokenize


FINAL_ANSWER_INSTRUCTION = (
    "Finish your private reasoning with </think>. After </think>, output exactly "
    "one complete ```python code block defining ModelNew. Put every import, helper "
    "and kernel needed by ModelNew inside that single block. Do not output prose, "
    "a second implementation or another code block after it. End your response "
    "immediately after the closing code fence."
)


def parse_final_answer(text, *, require_think_close=True, terminal_tokens=()):
    text = str(text)
    while True:
        stripped = text.rstrip()
        suffix = next((t for t in terminal_tokens if t and stripped.endswith(t)), None)
        if suffix is None:
            text = stripped
            break
        text = stripped[:-len(suffix)]
    closing = text.find("</think>")
    if closing < 0:
        if require_think_close:
            return {"valid": False, "reason": "missing_think_close", "code": ""}
        answer = text
    else:
        # The opening think token may be part of the prompt, not the completion.
        answer = text[closing + len("</think>"):]
    opening = re.match(r"\A\s*```python[ \t]*\r?\n", answer)
    if opening is None:
        return {"valid": False, "reason": "final_answer_not_python_block", "code": ""}
    body = answer[opening.end():]
    for fence in re.finditer(r"(?m)^```[ \t]*(?:\r?$)", body):
        code = body[:fence.start()]
        try:
            list(tokenize.generate_tokens(io.StringIO(code).readline))
        except tokenize.TokenError as error:
            if "multi-line string" in str(error):
                continue
        except (SyntaxError, IndentationError):
            pass
        if body[fence.end():].strip():
            return {"valid": False, "reason": "content_after_final_block", "code": ""}
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return {"valid": False, "reason": "invalid_python_syntax", "code": ""}
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"]
        if len(classes) != 1:
            return {"valid": False, "reason": "modelnew_definition_count", "code": ""}
        return {"valid": True, "reason": "ok", "code": code.strip()}
    return {"valid": False, "reason": "unclosed_final_block", "code": ""}


def apply_contract_result(result, contract, *, penalty=-0.5):
    result = dict(result)
    task_reward = float(result.get("score", result.get("reward", 0.0)))
    result.update(
        final_answer_contract_enabled=True,
        final_answer_format_valid=bool(contract["valid"]),
        final_answer_format_reason=contract["reason"],
        final_answer_code_sha256=hashlib.sha256(contract.get("code", "").encode()).hexdigest(),
        final_answer_task_reward=task_reward,
        final_answer_task_success=bool(result.get("success", False)),
        final_answer_positive_blocked=not bool(contract["valid"]),
    )
    if not contract["valid"]:
        if not result.get("infrastructure_failure", False) and task_reward > -1.0:
            result["score"] = result["reward"] = float(penalty)
        result["success"] = False
        result["stage_correctness_eligible"] = False
        result["stage_correctness_applied"] = False
        result["stage_correctness_reward"] = 0.0
    return result


def has_task_contrast(infos):
    if not any(i.get("final_answer_contract_enabled", False) for i in infos):
        return True
    anchors = [i for i in infos if i.get("final_answer_format_valid", False) and (
        i.get("success", False) or (
            i.get("stage_correctness_eligible", False)
            and float(i.get("stage_correctness_reward", 0.0)) > 0.0
        )
    )]
    return any(abs(float(a["final_answer_task_reward"]) - float(b["final_answer_task_reward"])) > 1e-8
               for a in anchors for b in infos)


def repair_task_contrast_selection(indices, infos, uids, response_mask):
    """Keep an actual task contrast after the existing 8-of-N selector."""
    selected = [int(i) for i in indices]
    for uid in dict.fromkeys(uids[i] for i in selected):
        positions = [j for j, i in enumerate(selected) if uids[i] == uid]
        group = [selected[j] for j in positions]
        if has_task_contrast([infos[i] for i in group]):
            continue
        pool = [i for i, candidate_uid in enumerate(uids) if candidate_uid == uid
                and not infos[i].get("infrastructure_failure", False)
                and bool(response_mask[i].any())]
        pair = next(((a, b) for a in pool for b in pool if a != b
                     and has_task_contrast([infos[a], infos[b]])), None)
        if pair is None or len(positions) < 2:
            raise ValueError("Selected group has only a format contrast, not a task contrast")
        replacement = list(dict.fromkeys([*pair, *group, *pool]))[:len(group)]
        if len(replacement) != len(group):
            raise ValueError("Cannot preserve retained group size")
        for position, index in zip(positions, replacement):
            selected[position] = index
    return selected


def clamp_format_positive_advantages(data):
    import torch

    infos = data.non_tensor_batch.get("reward_extra_info", [])
    if not any(isinstance(i, dict) and i.get("final_answer_contract_enabled", False) for i in infos):
        return data
    advantages = data.batch["advantages"]
    if len(infos) != advantages.shape[0]:
        raise ValueError("Contract metadata/advantage length mismatch")
    blocked = torch.tensor([bool(i.get("final_answer_positive_blocked", False)) for i in infos],
                           device=advantages.device).unsqueeze(-1)
    positive = blocked & (advantages > 0)
    data.meta_info["format_positive_advantages_clamped"] = int(positive.any(dim=-1).sum().item())
    data.batch["advantages"] = torch.where(positive, torch.zeros_like(advantages), advantages)
    return data
