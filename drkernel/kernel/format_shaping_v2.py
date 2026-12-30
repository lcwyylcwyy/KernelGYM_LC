"""Boundary-independent repetition diagnostics; never change task eligibility."""

import ast
from collections import Counter
import hashlib
import io
import math
import re
import tokenize


def source_sha256(code):
    return hashlib.sha256(code.strip().encode()).hexdigest()


def fenced_python_blocks(text):
    """Return real line fences, ignoring fence literals inside Python strings."""
    blocks = []
    cursor = 0
    opening_re = re.compile(r"(?<!`)```(python|py)?[ \t]*\r?\n", re.IGNORECASE)
    closing_re = re.compile(r"(?m)^[ \t]*```[ \t]*(?:\r?$)")
    while match := opening_re.search(text, cursor):
        code_start = match.end()
        found = False
        for closing in closing_re.finditer(text, code_start):
            code = text[code_start:closing.start()]
            try:
                list(tokenize.generate_tokens(io.StringIO(code).readline))
            except tokenize.TokenError as error:
                if "multi-line string" in str(error):
                    continue
            except (SyntaxError, IndentationError):
                pass
            blocks.append(dict(start=match.start(), end=closing.end(), code=code,
                               closed=True, language=match.group(1) or ""))
            cursor = closing.end()
            found = True
            break
        if not found:
            blocks.append(dict(start=match.start(), end=len(text),
                               code=text[code_start:], closed=False,
                               language=match.group(1) or ""))
            break
    return blocks


def implementation_signature(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None, 0
    classes = [node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "ModelNew"]
    complete = [node for node in classes if any(
        isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        and child.name == "forward" for child in node.body)]
    if not complete:
        return None, len(classes)
    normalized = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(normalized.encode()).hexdigest(), len(classes)


def invalid_program_fingerprint(code):
    names = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.NAME:
                names.append(token.string)
    except (tokenize.TokenError, SyntaxError, IndentationError):
        pass
    pairs = set(zip(names, names[1:]))
    if ("class", "ModelNew") in pairs and ("def", "forward") in pairs:
        return source_sha256(code)
    return None


def inspect_output_v2(text, *, terminal_tokens=()):
    text = str(text)
    while True:
        text = text.rstrip()
        terminal = next((t for t in terminal_tokens if t and text.endswith(t)), None)
        if terminal is None:
            break
        text = text[:-len(terminal)]
    blocks = fenced_python_blocks(text)
    closes = [m.start() for m in re.finditer(re.escape("</think>"), text)
              if not any(b["start"] <= m.start() < b["end"] for b in blocks)]
    close = closes[0] if closes else None
    counts = Counter()
    invalid_counts = Counter()
    definitions = 0
    maximum_definitions = 0
    complete_modules = 0
    for block in blocks:
        if not block["closed"]:
            continue
        signature, class_count = implementation_signature(block["code"])
        definitions += class_count
        maximum_definitions = max(maximum_definitions, class_count)
        if signature is not None:
            counts[signature] += 1
            complete_modules += 1
        elif fingerprint := invalid_program_fingerprint(block["code"]):
            invalid_counts[fingerprint] += 1
    invalid_duplicates = sum(max(0, count - 1) for count in invalid_counts.values())
    duplicates = sum(max(0, count - 1) for count in counts.values()) + invalid_duplicates
    repeated = duplicates > 0 or maximum_definitions > 1
    final_blocks = [] if close is None else [b for b in blocks if b["start"] > close]
    valid = False
    reason = "missing_think_close" if close is None else "final_answer_not_one_python_block"
    if close is not None and len(closes) == 1 and len(final_blocks) == 1:
        block = final_blocks[0]
        signature, class_count = implementation_signature(block["code"])
        before = text[close + len("</think>"):block["start"]]
        after = text[block["end"]:]
        valid = bool(block["closed"] and block["language"] == "python"
                     and signature is not None and class_count == 1
                     and not before.strip() and not after.strip())
        if valid:
            reason = "ok"
    # No-boundary answers also fail final format: hiding the boundary can never
    # make an otherwise identical repeated implementation cheaper.
    cost = min(0.5, 0.10 * (close is None) + 0.10 * (not valid)
               + 0.25 * repeated)
    return dict(valid=valid, reason=reason, boundary_known=close is not None,
                boundary_count=len(closes), complete_modules=complete_modules,
                modelnew_definitions=definitions, duplicate_modules=duplicates,
                duplicate_invalid_modules=invalid_duplicates,
                repeated_implementation=repeated, cost=cost,
                missing_think_close=close is None,
                code=final_blocks[0]["code"].strip() if valid else "")


def apply_output_reward_v2(result, diagnostic, *, evaluated_code_sha256=""):
    shaped = dict(result)
    task_reward = float(result.get("score", result.get("reward", 0.0)))
    cost = float(diagnostic["cost"])
    if not math.isfinite(task_reward) or not math.isfinite(cost) or not 0 <= cost <= .5:
        raise ValueError("Nonfinite reward or invalid output-format cost")
    reward = task_reward
    if not result.get("infrastructure_failure", False) and task_reward > -1:
        if task_reward > 0:
            reward = task_reward * (1 - cost)
        elif task_reward == 0 and result.get("runnable", False) and not result.get("correctness", False):
            reward = -.1 * cost
    shaped.update(score=reward, reward=reward,
                  final_answer_contract_enabled=True,
                  final_answer_reward_mode="soft_v2_with_format_aux",
                  final_answer_task_reward=task_reward,
                  final_answer_task_success=bool(result.get("success", False)),
                  final_answer_format_valid=diagnostic["valid"],
                  final_answer_format_reason=diagnostic["reason"],
                  final_answer_boundary_known=diagnostic["boundary_known"],
                  final_answer_duplicate_modules=diagnostic["duplicate_modules"],
                  final_answer_repeated_implementation=diagnostic["repeated_implementation"],
                  final_answer_format_cost=cost,
                  final_answer_soft_reward=reward,
                  final_answer_reward_adjustment=reward-task_reward,
                  final_answer_evaluated_code_sha256=evaluated_code_sha256,
                  final_answer_positive_blocked=False)
    return shaped


def canonical_teacher_response(text, evaluated_code, *, eos_token, terminal_tokens=()):
    """Keep existing reasoning prefix and the exact evaluated source, no invented CoT."""
    text = str(text).rstrip()
    # Native EOS may be adjacent to the last fence. Remove only trailing control
    # tokens, never occurrences inside source or reasoning.
    while terminal := next((token for token in (eos_token, *terminal_tokens)
                            if token and text.endswith(token)), None):
        text = text[:-len(terminal)].rstrip()
    code = evaluated_code.strip()
    signature, class_count = implementation_signature(code)
    if signature is None or class_count != 1:
        raise ValueError("Teacher needs one syntactically valid complete ModelNew")
    blocks = fenced_python_blocks(text)
    matching = [b for b in blocks if b["closed"] and b["code"].strip() == code]
    if not matching:
        raise ValueError("Evaluated source is not an intact fenced block")
    first_module = next(b for b in blocks if b["closed"]
                        and implementation_signature(b["code"])[0] is not None)
    prefix = text[:first_module["start"]]
    # Only retain reasoning before an actual boundary outside fenced code.
    boundaries = [m.start() for m in re.finditer(re.escape("</think>"), prefix)
                  if not any(b["start"] <= m.start() < b["end"] for b in blocks)]
    if boundaries:
        prefix = prefix[:boundaries[0]]
    if (re.search(r"(?m)^[ \t]*class[ \t]+ModelNew\b", prefix)
            and re.search(r"(?m)^[ \t]*def[ \t]+forward\b", prefix)):
        raise ValueError("Reasoning prefix retains an unfenced ModelNew implementation")
    if "<|im_start|>" in prefix or "<|im_end|>" in prefix:
        raise ValueError("Embedded assistant conversation is not a reasoning prefix")
    if re.search(r"</?\s*(?:idea|notes|kernel|summary)\s*>", prefix):
        raise ValueError("XML-style reasoning is forbidden")
    prefix = prefix.removeprefix("<think>").rstrip()
    # A target with no authentic reasoning would train empty CoT; skip it.
    if not prefix:
        raise ValueError("No authentic nonempty reasoning prefix")
    prefix += "\n"
    target = "</think>\n\n```python\n" + code + "\n```"
    return dict(prefix=prefix, target=target, response=prefix + target + eos_token,
                code=code, code_sha256=source_sha256(code))
