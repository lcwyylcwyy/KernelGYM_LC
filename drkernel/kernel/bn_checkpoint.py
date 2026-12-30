"""Save bytes, then wait for the sole tracker writer's verified release."""
from pathlib import Path
import json
import time

def wait_release(root, step, timeout=900):
    due = time.monotonic() + timeout
    ready = root.parent / 'bridge_archive_ready'
    failed = root.parent / 'ssd_writer_error.txt'
    while True:
        if failed.exists():
            raise RuntimeError(f"SSD writer exited: {failed.read_text()[-2400:]}")
        if ready.is_file() and int(ready.read_text()) == step:
            if int((root / 'bn_verified/LATEST').read_text()) != step:
                raise RuntimeError('BN release and verified step disagree')
            if int((root / 'latest_checkpointed_iteration.txt').read_text()) != step:
                raise RuntimeError('BN release and public tracker disagree')
            return
        if time.monotonic() >= due:
            raise RuntimeError(f'BN save {step} not released: see {root.parent}/archive.log')
        time.sleep(.2)

def save_and_mark(trainer):
    root = Path(trainer.config.trainer.default_local_dir)
    step = trainer.global_steps
    wait_release(root, step - 1)
    trainer._save_checkpoint()
    if int((root/'latest_checkpointed_iteration.txt').read_text()) != step - 1:
        raise RuntimeError('Non-store writer advanced BN tracker')
    folder = root / f'global_step_{step}'
    pending = folder / '.written.tmp'
    pending.write_text(json.dumps({'step': step, 'time': time.time()}))
    pending.replace(folder / '.ssd_written')
