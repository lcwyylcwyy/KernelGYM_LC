"""Only for pinned dual-mode correctness sources in the BND pool."""
import hashlib
import torch
from .bn_dual_hashes import MODES


def requested(source):
    return MODES.get(hashlib.sha256(source.strip().encode()).hexdigest())


def set_trial(model, candidate, mode, trial, report):
    training = mode == "train" or (mode == "switch" and trial not in (0, 3))
    report["bn_mode"] = "train" if training else "eval"
    if mode == "switch":
        model.train(training)
        candidate.train(training)
    if model.norm.training != training:
        raise ValueError("invalid reference mode")
    return training


def check_buffers(model, candidate, training):
    ref = model.norm
    dst = getattr(candidate, "norm", candidate)
    for name in ("running_mean", "running_var", "num_batches_tracked"):
        actual = getattr(dst, name, None)
        expected = getattr(ref, name)
        if not isinstance(actual, torch.Tensor) or actual.shape != expected.shape or actual.dtype != expected.dtype:
            return "missing_or_invalid_" + name
        if name == "num_batches_tracked":
            valid = torch.equal(actual, expected)
        else:
            valid = torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)
        if not valid:
            return "incorrect_" + name
    return None


def audit_both(detect, model, candidate, metadata, result):
    # Audit each branch separately; a passing train branch cannot conceal an eval fallback.
    scores = {}
    try:
        for training in (False, True):
            model.train(training)
            candidate.train(training)
            bad = detect()
            cov = dict(metadata.get("triton_semantic_coverage") or {})
            label = "train" if training else "eval"
            scores[label] = {k: cov.get(k, 0.0) for k in ("op_coverage", "byte_coverage")}
            scores[label]["rejected"] = bool(bad)
            metadata["bn_branch_audit"] = scores
            if bad:
                return True
        for k in ("op_coverage", "byte_coverage"):
            cov[k] = min(scores["eval"][k], scores["train"][k])
        cov["passes_threshold"] = min(cov["op_coverage"],cov["byte_coverage"]) >= cov.get("threshold",0.5)
        metadata["triton_semantic_coverage"] = cov
        result.metadata.update(bn_branch_audit=scores, triton_semantic_coverage=cov)
        return False
    finally:
        model.train()
        candidate.train()
