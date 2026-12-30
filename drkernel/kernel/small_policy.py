"""Compatibility constants for the signed BN grading helpers only. No BN sampler."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
RUN=Path('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_from7000_r3')
import os
if os.environ.get('WR2_R3_LINEAGE')=='A':
    RUN=RUN.with_name('wr2_after6950')
PINS={'training_bridge.json':'76be8c56d3055f4668a734cff79ee467adc28046ea804ffd17ea6bd2ccdfd617'}
