"""Fresh interpreter using the original signed R2 package only."""
import sys
from pathlib import Path
ops=Path(__file__).resolve().parent
sys.path.insert(0,str(ops.parents[1]/'wr2_segments'))
from recover_r2 import *
from seal_r2 import validate
def restore():
    assert HERE==ops.parents[1]/'wr2_segments' and not os.environ.get('WR2_R3_LINEAGE')
    s=readj(ops/'fallback.json')['restore']
    assert sys.argv[1:]==['restore',str(s)] and not (ops/'first_verified.json').exists()
    with exclusive(HERE/'recovery.lock'):
        with exclusive(HERE/'controller.lock'):
            validate()
            assert latest()==verified()==s and no_driver()
            checkpoint(s)
            while not available():time.sleep(3)
            atomic(ops/'return_r2_started.json',dict(step=s,time=time.time()))
            try:
                if launch(s,None)==TARGET:return
            except Exception:
                if not cause(R,verified()):raise
        follow_owner()
if __name__=='__main__':restore()

