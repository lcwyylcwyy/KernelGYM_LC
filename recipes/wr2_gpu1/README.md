# WR2 GPU1 correctness source snapshot (2026-12-30)

This branch records the GPU1 single-turn correctness implementation at the
step 7651 grading-memory handoff, based on origin/main at 688dce1aca.
It is a source archive, not a runnable release or a model distribution.

* drkernel/kernel and drkernel/verl_patch contain the G2 trainer sources,
  including staged rewards, BN dual-mode checks, review and runnable slots.
* kernelgym contains the grading worker sources from snapshot
  a7015a0ab24bdc30586b1a8cc37d1127196af928ac440925f75f9fd19874152c.
* verl.patch captures the runtime package changes relative to the existing
  drkernel/verl gitlink c780fc34b45e01a1538d6386947585d4f7370bef.
  In a clean checkout with the submodule initialized at that revision,
  verify with `git -C drkernel/verl apply --check ../../recipes/wr2_gpu1/verl.patch`.
  Remove `--check` to apply in a development checkout.
* g2 contains the host-side training helpers; deploy and grading_memory
  contain pool startup, memory-release checks, handoff and test sources.
  The BN template contains task fingerprints, not task bodies.

The helpers preserve machine-specific paths, device bindings, service IDs
and checkpoint guards for audit. They expect the original deployment layout,
including drkernel beneath the trainer root. Do not run these scripts on a
live host from this checkout. Some tests require the original service state.
Weights, data banks, saved responses, credentials, approvals, runtime seals,
crontabs, restart ledgers and result logs are not part of this snapshot.
