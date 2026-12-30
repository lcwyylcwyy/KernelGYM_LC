"""Soft output-format shaping; task eligibility and native reasoning stay intact."""

import hashlib
import io
import math
import re
import tokenize

from kernel.final_answer_contract import parse_final_answer


def _closed_fences(answer):
    blocks = []
    cursor = 0
    while True:
        opening = re.search(r"(?m)^[ \t]*```([^`\r\n]*)\r?\n", answer[cursor:])
        if opening is None:
            return blocks, False
        code_start = cursor + opening.end()
        language = opening.group(1).strip()
        closing = None
        for fence in re.finditer(r"(?m)^[ \t]*```[ \t]*(?:\r?$)", answer[code_start:]):
            code = answer[code_start:code_start + fence.start()]
            if language == "python":
                try:
                    list(tokenize.generate_tokens(io.StringIO(code).readline))
                except tokenize.TokenError as error:
                    if "multi-line string" in str(error):
                        continue
                except (SyntaxError, IndentationError):
                    pass
            closing = code_start + fence.end()
            blocks.append((language, code))
            break
        if closing is None:
            return blocks, True
        cursor = closing


def inspect_soft_final_answer(text, *, terminal_tokens=()):
    while True:
        text = text.rstrip()
        terminal = next((token for token in terminal_tokens if token and text.endswith(token)), None)
        if terminal is None:
            break
        text = text[:-len(terminal)]
    strict = parse_final_answer(text, require_think_close=True, terminal_tokens=terminal_tokens)
    result = dict(strict)
    if "</think>" not in text:
        # Do not classify reasoning drafts as repeated final answers.
        result.update(severity=0.5, violation_kind="missing_think_close", boundary_known=False)
        return result
    result["boundary_known"] = True
    if strict["valid"]:
        result.update(severity=0.0, violation_kind="none")
        return result
    answer = text.split("</think>", 1)[1]
    blocks, unclosed = _closed_fences(answer)
    if len(blocks) > 1 or (blocks and unclosed):
        result.update(severity=1.0, violation_kind="multiple_final_blocks")
    elif (len(blocks) == 1 and not unclosed and blocks[0][0] == "python"
          and strict["reason"] in {"final_answer_not_python_block", "content_after_final_block"}):
        result.update(severity=0.25, violation_kind="prose_outside_final_block")
    else:
        result.update(severity=1.0, violation_kind=strict["reason"])
    return result


def apply_soft_format_reward(result, diagnostic, *, positive_discount=0.2, wrong_penalty=0.05):
    severity = float(diagnostic["severity"])
    if not (math.isfinite(severity) and 0.0 <= severity <= 1.0):
        raise ValueError("Format severity must be finite and in [0,1]")
    if not (0.0 <= positive_discount < 1.0 and 0.0 <= wrong_penalty <= 1.0):
        raise ValueError("Invalid soft-format coefficients")
    shaped = dict(result)
    task_reward = float(result.get("score", result.get("reward", 0.0)))
    reward = task_reward
    if not result.get("infrastructure_failure", False) and task_reward > -1.0:
        if task_reward > 0.0:
            reward = task_reward * (1.0 - positive_discount * severity)
        elif task_reward == 0.0 and result.get("runnable", False) and not result.get("correctness", False):
            reward = -wrong_penalty * severity
    shaped.update(
        score=reward,
        reward=reward,
        final_answer_contract_enabled=True,
        final_answer_reward_mode="soft_v1",
        final_answer_format_valid=bool(diagnostic["valid"]),
        final_answer_format_reason=diagnostic["reason"],
        final_answer_violation_kind=diagnostic["violation_kind"],
        final_answer_violation_severity=severity,
        final_answer_boundary_known=bool(diagnostic["boundary_known"]),
        final_answer_code_sha256=hashlib.sha256(diagnostic.get("code", "").encode()).hexdigest(),
        final_answer_task_reward=task_reward,
        final_answer_task_success=bool(result.get("success", False)),
        final_answer_soft_reward=reward,
        final_answer_reward_adjustment=reward - task_reward,
        final_answer_positive_blocked=False,
    )
    # Never clear success, StageSpec eligibility, raw correctness or coverage.
    return shaped
