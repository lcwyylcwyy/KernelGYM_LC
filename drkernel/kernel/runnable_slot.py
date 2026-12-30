"""Odd-slot extension only. Legacy sampler and bank remain byte-for-byte intact."""
import hashlib,json,os
from functools import lru_cache
from kernel import runnable_slot_base as base
from kernel.small_policy import ROOT
from kernel.special_asset_pins import ASSETS
assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in ASSETS.items())
enabled=base.enabled
spec=base.spec
failure_count=base.failure_count

def active():
    return os.environ.get('WR2_SMALL_SPECIAL','1')!='0'

def require_compatible(state):
    if active():return
    from kernel.wr2_review import extended,initial
    if (state.get('bank')==extended()['sha256'] or len(state.get('scores',()))>len(initial()['rows'])
            or 'special_v1' in state.get('runnable',{})):
        raise ValueError('WR2_SMALL_SPECIAL=0 cannot read an expanded WR2 checkpoint; unset it or use a pre-migration checkpoint')

def startup():
    from kernel.wr2_review import bank_spec
    return (f'WR2_SMALL_SPECIAL={int(active())} review_rows={len(bank_spec()["rows"])} '
            f'special_rows={len(extra()["rows"]) if active() else 0} special_sha={extra()["sha"]}')

@lru_cache(None)
def extra():
    data=json.loads((ROOT/'special.json').read_bytes())
    assert hashlib.sha256((ROOT/'special.parquet').read_bytes()).hexdigest()==data['sha']
    assert len(data['rows'])==len({r['uid'] for r in data['rows']})
    assert not ({r['uid'] for r in data['rows']}&{r['uid'] for r in spec()['rows']})
    assert sum(not r['guard'] and r['family']!='X' for r in data['rows'])<=100
    return data

@lru_cache(None)
def groups():
    result={}
    for i,r in enumerate(extra()['rows']):
        result.setdefault(r['family'],{}).setdefault(r['level'],[]).append(i)
    return [(name,sorted(levels),levels) for name,levels in result.items()]

def dataset(trainer):
    orig=base.dataset(trainer)
    if not active():return orig
    import pandas as pd
    data=pd.read_parquet(ROOT/'special.parquet')
    assert [v['uuid'] for v in data.extra_info]==[r['uid'] for r in extra()['rows']]
    orig.dataframe=pd.concat([orig.dataframe,data],ignore_index=True)
    return orig

def create():
    return dict(version=1,bank=extra()['sha'],rotate=0,head=0,
                last=[-1]*len(extra()['rows']),until=[0]*len(extra()['rows']),due={},
                families={name:dict(at=len(keys)-1,turn=0,window=[],master=False,skip=0)
                          for name,keys,_ in groups()})

def validate(s):
    assert s['version']==1 and s['bank']==extra()['sha']
    assert len(s['last'])==len(s['until'])==len(extra()['rows'])
    assert 0<=s['rotate']<max(1,len(groups())) and s['head']==max(s['last'],default=-1)+1
    assert set(s['families'])=={k for k,_,_ in groups()}
    assert all(extra()['rows'][int(i)]['guard'] and s['until'][int(i)]==v for i,v in s['due'].items())
    for name,levels,_ in groups():
        f=s['families'][name]
        assert 0<=f['at']<len(levels) and len(f['window'])<=4 and all(0<=v<=16 for v in f['window'])

def check_saved(state,step):
    require_compatible(state)
    base.check_saved(state,step)
    if active() and 'special_v1' in state.get('runnable',{}):validate(state['runnable']['special_v1'])

class SpecialPractice:
    def __init__(self,state,step):
        self.base=base.Practice(state,step)
        r=state['runnable']
        if 'special_v1' not in r:r['special_v1']=create()
        self.s=r['special_v1']
        validate(self.s)
        self.step=step
        self.offset=len(self.base.rows)
        self.rows=self.base.rows+extra()['rows']
        self.accepted=0
        self.seen=set()
        # The fourth odd slot always spends its entire budget on legacy practice.
        self.fallback=(step//2)%4==3
        self.pending=None

    def pick(self):
        s=self.s
        for _ in groups():
            name,levels,by_level=groups()[s['rotate']]
            s['rotate']=(s['rotate']+1)%len(groups())
            f=s['families'][name]
            if f['master']:
                f['skip']=(f['skip']+1)%5
                if f['skip']:continue
            def available(i):
                return self.offset+i not in self.seen and self.step>=s['until'][i]
            def old(i):return (s['last'][i],i)
            ids=[i for i in by_level[levels[f['at']]] if available(i)]
            guards=[i for i in ids if extra()['rows'][i]['guard']]
            hard=[i for i in ids if not extra()['rows'][i]['guard']]
            due=[int(i) for i,h in s['due'].items() if h<=self.step and available(int(i)) and extra()['rows'][int(i)]['family']==name]
            if due:i=min(due,key=lambda i:(s['due'][str(i)],old(i)))
            elif (f['turn']+1)%4==0 and guards:i=min(guards,key=old)
            elif hard:i=min(hard,key=old)
            else:continue
            f['turn']+=1
            s['last'][i]=s['head'];s['head']+=1
            return self.offset+i
        return None

    def propose(self):
        if self.accepted or len(self.seen)>=4:return None
        assert self.pending is None
        i=None if self.fallback or len(self.seen)==3 else self.pick()
        if i is None:
            self.fallback=True
            i=self.base.propose()
        if i is not None:
            assert i not in self.seen
            self.seen.add(i)
            self.pending=i
        return i

    def assess(self,i,stats,ready,infos):
        assert self.pending==i and not self.accepted
        self.pending=None
        if i<self.offset:
            old=self.base.assess(i,stats,ready,infos)
            self.accepted=int(old)
            stats.update(practice_family='legacy',practice_level='legacy',practice_guard=False,
                         practice_accepted=bool(old),practice_right=stats['clean_correct_samples'])
            return old
        r=self.rows[i];j=i-self.offset;s=self.s
        name=r['family'];f=s['families'][name]
        failed,unknown=failure_count(infos)
        correct=stats['clean_correct_samples']
        complete=(stats['output_samples']==len(infos)==16 and not stats['masked_samples'] and not unknown)
        self.accepted=int(complete and ready and 1<=correct<=11)
        cooldown=0
        if complete:
            cooldown=30 if correct==0 else (100 if correct>=12 else 20)
            if r['guard']:
                if correct<=12:
                    cooldown=10
                    s['due'][str(j)]=self.step+cooldown
                else:s['due'].pop(str(j),None)
            else:
                levels=next(levels for k,levels,_ in groups() if k==name)
                assert levels[f['at']]==r['level']
                f['window']=(f['window']+[correct])[-4:]
                high=len(f['window'])==4 and sum(f['window'])>=48
                down=f['window'][-3:]==[0,0,0]
                was=f['at']
                if down:f['at']=max(0,was-1)
                elif high:f['at']=min(len(levels)-1,was+1)
                if was!=f['at']:f['window']=[]
                master=high and was==len(levels)-1
                if master!=f['master']:f.update(master=master,skip=0)
        s['until'][j]=self.step+cooldown
        if str(j) in s['due']:s['until'][j]=s['due'][str(j)]
        stats.update(runnable_failures=failed,runnable_unknown=unknown,runnable_cooldown=cooldown,
                     runnable_lane='special',practice_family=name,practice_level=r['level'],
                     practice_guard=r['guard'],practice_complete=complete,practice_right=correct,
                     practice_accepted=bool(self.accepted))
        return bool(self.accepted)

def Practice(state,step):
    require_compatible(state)
    if not active():return base.Practice(state,step)
    return SpecialPractice(state,step)
