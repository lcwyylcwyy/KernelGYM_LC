from pause import *
from seal_r2 import validate
import subprocess,importlib,ast,asyncio,copy
from kernel import dual_general as dg, bridge_grade
from kernel.wr2_review import bank_spec
from kernel.kernel_trainer import HardPromptQueueScheduler
from observe_wr2 import record_window
from eval_loop import ROOT, kb, measure
from resume_r2 import checkpoint
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
validate()
assert measure.RUN==kb.RUN==R and HERE.parent==D
assert not (R/'driver_started.json').exists() and not (HERE/'authorized.json').exists()
orig=D.parent/'wr2_both_r2'
for path in (orig/'drkernel').rglob('*.py'):
    rel=path.relative_to(orig)
    if str(rel) in {'drkernel/kernel/'+n+'.py' for n in ['wr2_review','kernel_trainer','small_policy']}|{'drkernel/verl/verl/trainer/ppo/ray_trainer.py'}:continue
    x=path.read_bytes().replace(b'wr2_after6950',b'wr2_from7000_r3')
    assert (D/rel).read_bytes()==x,rel
assert sha(D/'drkernel/kernel/staged_collection.py')==sha(orig/'drkernel/kernel/staged_collection.py')
for k in ['eligible.json','training_bridge.json','wr2_bn_targets.json']:assert sha(D/k)==sha(orig/k)
for path in [*D.glob('*.py'),*HERE.glob('*.py')]:compile(path.read_bytes(),str(path),'exec')
for path in [*D.glob('*.sh'),*HERE.glob('*.sh')]:subprocess.run(['bash','-n',path],check=True)
assert checkpoint(7000)['hard']==170
assert ROOT==HERE/'measure'
rows=bank_spec()['rows']
assert len(rows)==592+sum(1<=n<=11 and not missing for _,_,n,missing in readj(HERE/'scores.json'))
for t in rows[592:]:
    assert t['meta']['ref'] in bridge_grade.TASKS and t['lane']=='Wide'
    assert t['meta']['ref'] not in dg.eligible()
assert len({x['meta']['ref'] for x in rows[592:]})==len(rows)-592
with tempfile.TemporaryDirectory(dir=HERE) as folder:
    dg.RUN=Path(folder)
    old=readj(D.parent/'wr2_segments/inventory.json')
    ref=next(x['code'] for x in old if x['sha'] in dg.eligible())
    primary=dict(task_id='probe',correctness=True)
    calls=[]
    async def submit(x):
        calls.append(x)
        return dict(task_id=x['task_id'],status='cancelled')
    res=asyncio.run(bridge_grade.gate(dict(task_id='probe',reference_code=ref,kernel_code='class ModelNew: pass',bn_input_probe=True),primary,submit))
    assert res['status']=='cancelled' and len(calls)==1
    assert 'self.eval()' in calls[0]['kernel_code'] and 'self.eval()' in calls[0]['reference_code']
print('PASS isolated R3 source, config, observer & evaluation roots, 7001 dual gate, new rows',len(rows)-592)
