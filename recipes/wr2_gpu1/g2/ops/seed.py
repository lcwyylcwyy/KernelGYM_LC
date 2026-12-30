from pause import *
from ssd_store import Store,link,light
import copy
old=R.with_name('wr2_after6950')
assert S==7000 and TARGET==10000 and R.name==N.name==D.name=='wr2_from7000_r3'
cfg=config()
def dest(x):
    if isinstance(x,str):return x.replace(old.name,R.name)
    if isinstance(x,list):return [dest(y) for y in x]
    if isinstance(x,dict):return {k:dest(v) for k,v in x.items()}
    return x
compare=dest(readj(old/'resolved_config.json'))
compare['trainer'].update(total_training_steps=10000,resume_from_path=str(C/stepname(7000)))
assert compare==cfg
meta=readj(old/'checkpoints/bn_verified/7000.json')
p=N/'milestones'/stepname(S)
assert 'PASS 12' in (D/'stage.log').read_text()
assert (D/'stage.log').read_text().count('PASS 12')==1
for f,h in meta['sha256'].items():assert (f+' '+h) in (D/'stage.log').read_text()
C.mkdir(exist_ok=True)
db=Store(C,N,S)
assert not (C/stepname(S+1)).exists() and not (R/'driver_started.json').exists()
info=light(p,S,meta,True)
assert info['sizes']==meta['sizes']
link(p,C/stepname(S))
atomic(db.rec(S),meta)
atomic(TRACK,str(S))
atomic(db.v/'LATEST',str(S)+'\n')
atomic(R/'bridge_archive_ready',str(S))
atomic(D/'preview.json',cfg)
atomic(R/'resolved_config.json',cfg)
assert db.recover()==S
print('seed',S,db.c,info['sizes'])
