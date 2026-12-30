from pathlib import Path
import sys, json, os, hashlib, time
D=Path(__file__).resolve().parent
OLD=D.parent/'small_train'
B=D.parent/'small_probe/bridge6550'
R=Path('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_from7000_r3')
N=Path('/home/lingc1/training_runs/cufix_nvme/wr2_from7000_r3')
LINEAGE=os.environ.get('WR2_R3_LINEAGE','B')
assert LINEAGE in ('A','B')
if LINEAGE=='A':
    R=R.with_name('wr2_after6950')
    N=N.with_name('wr2_after6950')
C=R/'checkpoints'
M=C/'milestone_checkpoints'
TRACK=C/'latest_checkpointed_iteration.txt'
OPT='actor/optim_world_size_1_rank_0.pt'
MODEL='actor/model_world_size_1_rank_0.pt'
EXTRA='actor/extra_state_world_size_1_rank_0.pt'
QUEUE='hard_prompt_queue.pt'
G=2**30
PY='/home/lingc1/anaconda3/envs/drkernel-t34fix-vllm027-cu132/bin/python'
def readj(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,data):
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('w') as f:
        f.write(data if isinstance(data,str) else json.dumps(data,indent=2,ensure_ascii=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def latest():return int(TRACK.read_text())
def stepname(s):return 'global_step_'+str(s)

