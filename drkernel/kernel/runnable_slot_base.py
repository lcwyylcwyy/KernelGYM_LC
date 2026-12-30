"""One optional odd-step practice group; persisted inside the WR2 review checkpoint."""
import copy,hashlib,json,os,re
from functools import lru_cache
from kernel.small_policy import ROOT
import numpy as np

def enabled():
    return os.environ.get('WR2_RUNNABLE','1')=='1'

@lru_cache(None)
def spec():
    doc=json.loads((ROOT/'runnable.json').read_bytes())
    assert hashlib.sha256((ROOT/'runnable.parquet').read_bytes()).hexdigest()==doc['sha']
    assert len(doc['lanes'])==8 and len(doc['rows'])==len({r['uid'] for r in doc['rows']})
    return doc

def dataset(trainer):
    import pandas as pd
    data=copy.copy(trainer.train_dataset)
    data.dataframe=pd.read_parquet(ROOT/'runnable.parquet')
    assert len(data)==len(spec()['rows'])
    return data

INFRA=re.compile(r'out[ _-]*of[ _-]*memory|(?:^|[^a-z])oom(?:[^a-z]|$)|alloc_failed|timed?[ _-]*out|cancel[le]*d|unresolved|infrastructure.failure|no.result|device.lost',re.I)
def failure_count(infos):
    failures=unknown=0
    for x in infos:
        flag=x.get('runnable')
        detail=' '.join(str(x.get(k) or '') for k in ('status','finish_type','error','error_code','error_message','runtime_error'))
        if (not isinstance(flag,(bool,np.bool_)) or x.get('infrastructure_failure') or x.get('unresolved')
            or x.get('oom') or x.get('timeout') or x.get('cancelled') or INFRA.search(detail)):
            unknown+=1
        elif not flag:failures+=1
    return failures,unknown

def check_saved(state,step):
    from kernel.wr2_review import bank_spec
    bank=bank_spec()
    assert state['bank']==bank['sha256'] and len(state['scores'])==len(state['last'])==len(bank['rows'])
    if step%2 or 'runnable' in state:
        r=state['runnable']
        assert r['version']==1 and r['bank']==spec()['sha']
        assert len(r['last'])==len(r['until'])==len(spec()['rows'])
        assert 0<=r['rotate']<8 and r['head']==max(r['last'])+1

class Practice:
    def __init__(self,state,step):
        assert step%2
        self.step=step
        data=spec()
        self.lanes=data['lanes']
        self.rows=data['rows']
        self.seen=set()
        self.accepted=0
        if 'runnable' not in state:
            state['runnable']=dict(version=1,bank=data['sha'],rotate=0,head=0,last=[-1]*len(self.rows),until=[0]*len(self.rows))
        self.s=state['runnable']
        assert self.s['version']==1 and self.s['bank']==data['sha']
        assert len(self.s['last'])==len(self.s['until'])==len(self.rows)

    def propose(self):
        if self.accepted or len(self.seen)>=4:return None
        s=self.s
        for _ in self.lanes:
            lane=self.lanes[s['rotate']]
            s['rotate']=(s['rotate']+1)%len(self.lanes)
            idx=min((i for i,x in enumerate(self.rows) if x['lane']==lane and i not in self.seen
                    and self.step>=s['until'][i]),key=lambda i:(s['last'][i],i),default=None)
            if idx is not None:
                s['last'][idx]=s['head']
                s['head']+=1
                self.seen.add(idx)
                return idx
        return None

    def assess(self,i,stats,ready,infos):
        assert i in self.seen and not self.accepted
        failed,unknown=failure_count(infos)
        correct=stats['clean_correct_samples']
        complete=(stats['output_samples']==len(infos)==16 and not stats['masked_samples'] and not unknown)
        self.accepted=int(complete and ready and 1<=correct<=11 and failed>=3)
        cooldown=0
        if complete:
            if not correct:cooldown=100
            elif correct>=12 or failed<3:cooldown=200
        self.s['until'][i]=self.step+cooldown
        stats.update(runnable_failures=failed,runnable_unknown=unknown,runnable_cooldown=cooldown,
                     runnable_lane=self.rows[i]['lane'])
        return bool(self.accepted)

