from pathlib import Path
import sys,fcntl
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import *
STOP='stop_after_save.json'
def sealed():
    assert not (D/'TEST_ONLY').exists(), 'throwaway, not a launchable package'
    pin=(HERE/'seal.sha').read_text().strip()
    assert __debug__ and pin==sha(D/'pins.json') and seal()==readj(D/'pins.json')
    expected=config()
    if LINEAGE=='A':
        expected['trainer'].update(total_training_steps=7100,resume_from_path=str(C/stepname(6950)))
        pin='8d8f40d78ff5cdd4ff0fe04a1ba9bea999fe6a3aa38bdad36fb3768974024da5'
    else:assert readj(D/'preview.json')==expected
    assert expected==readj(R/'resolved_config.json')
    assert readj(R/'launch_manifest.json')['pins_sha256']==pin
    assert readj(R/'launch_manifest.json')['config_sha256']==sha(R/'resolved_config.json')
def verified():return int((C/'bn_verified/LATEST').read_text())

