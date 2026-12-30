"""Input seeding helpers for anti-cache evaluation paths."""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from typing import Iterator

import torch


SEED_MODULUS = 2**32 - 1
INPUT_SEED_ENV = "MOSAIK_INPUT_SEED"
EVAL_NONCE_ENV = "KERNELGYM_EVAL_NONCE"


def normalize_seed(seed: int) -> int:
    value = int(seed) % SEED_MODULUS
    return value if value > 0 else 1


def make_eval_nonce(seed_num: int, namespace: str = "kernelgym") -> str:
    env_nonce = os.environ.get(EVAL_NONCE_ENV)
    if env_nonce:
        return env_nonce
    return f"{namespace}:seed={int(seed_num)}"


def derive_trial_seed(seed_num: int, trial_id: int, *, nonce: str | None = None) -> int:
    base_nonce = nonce or make_eval_nonce(seed_num)
    payload = f"{base_nonce}:trial={int(trial_id)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return normalize_seed(int.from_bytes(digest, "little"))


@contextmanager
def input_seed_context(seed: int, *, env_var: str = INPUT_SEED_ENV) -> Iterator[None]:
    """Temporarily force get_inputs() seeding without leaking state.

    Mosaik datasets read ``MOSAIK_INPUT_SEED``. Older/non-mosaik datasets may
    still call ``torch.manual_seed(<fixed>)`` inside get_inputs(); remapping the
    manual seed calls makes those fixed seeds obey the harness-chosen seed.
    """

    forced_seed = normalize_seed(seed)
    old_env = os.environ.get(env_var)
    had_env = env_var in os.environ

    original_manual_seed = torch.manual_seed
    original_cuda_manual_seed = torch.cuda.manual_seed
    original_cuda_manual_seed_all = torch.cuda.manual_seed_all

    def manual_seed_remap(_seed):
        return original_manual_seed(forced_seed)

    def cuda_manual_seed_remap(_seed):
        return original_cuda_manual_seed(forced_seed)

    def cuda_manual_seed_all_remap(_seed):
        return original_cuda_manual_seed_all(forced_seed)

    os.environ[env_var] = str(forced_seed)
    torch.manual_seed = manual_seed_remap
    torch.cuda.manual_seed = cuda_manual_seed_remap
    torch.cuda.manual_seed_all = cuda_manual_seed_all_remap
    try:
        yield
    finally:
        torch.manual_seed = original_manual_seed
        torch.cuda.manual_seed = original_cuda_manual_seed
        torch.cuda.manual_seed_all = original_cuda_manual_seed_all
        if had_env:
            os.environ[env_var] = old_env or ""
        else:
            os.environ.pop(env_var, None)
