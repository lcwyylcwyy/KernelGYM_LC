import json,hashlib,os,subprocess,sys,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
OLD=D.parents[1]/'wr2_special_a2r1_20261229'
NEW=OLD.with_name('g2')
R=Path('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_after6950')
C=R/'checkpoints'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cursor():
    a,b,c=[int(p.read_text()) for p in [C/'bn_verified/LATEST',C/'latest_checkpointed_iteration.txt',R/'bridge_archive_ready']]
    assert a==b==c
    return a
def proof(directory,step):
    assert cursor()==step
    cp=C/f'global_step_{step}'
    cert=json.loads((C/f'bn_verified/{step}.json').read_bytes())
    assert cert['step']==step==json.loads((cp/'.ssd_written').read_bytes())['step']
    assert len(cert['sizes'])==5 and all((cp/k).stat().st_size==v>0 for k,v in cert['sizes'].items())
    target=directory/f'cursor{step}'
    target.mkdir(mode=0o700)
    for f in ['data.pt','hard_prompt_queue.pt']:
        shutil.copyfile(cp/f,target/f)
        assert sha(cp/f)==sha(target/f)
    assert cursor()==step
    for pkg in (OLD,NEW):
        env=dict(os.environ,WR2_R3_LINEAGE='A',WR2_RUNNABLE='1',WR2_SMALL_SPECIAL='1',
                 TMPDIR=str(target),PYTHONDONTWRITEBYTECODE='1')
        subprocess.run(['bash',pkg/'cpu.sh',D/'replay8.py',target,str(step),target/(pkg.name+'.json')],
                       env=env,check=True,timeout=75)
    a,b=[target/(p.name+'.json') for p in (OLD,NEW)]
    assert a.read_bytes()==b.read_bytes()
    print('identical 8+8, queue and 32-step replay',step,sha(a))
if __name__=='__main__':proof(D,cursor())
