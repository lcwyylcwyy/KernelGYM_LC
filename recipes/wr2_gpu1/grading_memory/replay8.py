"""Run independently in each package with its own imports, same frozen input."""
import sys, os, json, hashlib, runpy
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'ops'))
import recover_r2 as r
from special_replay import check_copy,HardPromptQueueScheduler,Review,Practice,loader,QUEUE,torch,check_saved
from kernel.wr2_review import pull
from kernel.staged_collection import collect_staged_prompts

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()

def replay(cp,s,fail):
    q=HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
    q.load(str(cp/QUEUE),s)
    ds=loader()
    ds.load_state_dict(torch.load(cp/'data.pt',map_location='cpu',weights_only=False))
    # Index in the exact same filtered dataset, not a raw parquet row number.
    def fresh():
        for b in ds:
            yield dict(extra_info=[dict(uuid='filtered:'+str(int(i))) for i in b])
    it=fresh()
    def subset(b,ii):
        return dict(extra_info=[b['extra_info'][j] for j in ii])
    out=[]
    for step in range(s+1,s+9):
        lane=Review(q.wr2_review,step)
        if step%2:lane=Practice(q.wr2_review,step)
        def take(n):
            b,_,hard=pull(q,it,step,n,subset)
            assert not hard
            return [dict(uid=u) for u in q._batch_key(b)]
        proposed=[]
        def extra():
            idx=lane.propose()
            if idx is None:return
            proposed.append(lane.rows[idx]['uid'])
            return dict(uid=proposed[-1],review_index=idx)
        def inspect(_,p,n):
            ok='review_index' not in p or not fail
            stats=dict(output_samples=n,masked_samples=0,clean_correct_samples=3 if ok else 0)
            if 'review_index' in p:
                if step%2:ok=lane.assess(p['review_index'],stats,ok,[dict(runnable=True)]*16)
                else:lane.observe(p['review_index'],stats,ok)
            return ok,stats
        kept,_=collect_staged_prompts(take(3),capacity=4,fetch_next=lambda:take(1)[0],
            review_next=extra,generate=lambda *a:1,inspect=inspect,concat=lambda a,b:b,
            defer=lambda *_:None,emit=lambda *a,**kw:None)
        assert len(kept)==4
        check_saved(q.wr2_review,step)
        out.append(dict(step=step,slots=[p.prompt['uid'] for p in kept],tried=proposed,
                        review=digest(q.wr2_review)))
    return out

if __name__=='__main__':
    cp,s,dest=Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])
    assert r.LINEAGE=='A' and os.environ['WR2_RUNNABLE']=='1' and not os.environ['CUDA_VISIBLE_DEVICES']
    assert r.D==Path.cwd()
    r.sealed()
    proof=check_copy(cp,s)
    result=dict(proof=proof,config=digest(r.resolved(s)),data=r.sha(cp/'data.pt'),queue=r.sha(cp/QUEUE),
                ledger=r.sha(r.LEDGER),attempts=len(r.readj(r.LEDGER)),normal=replay(cp,s,False),
                exhausted=replay(cp,s,True))
    assert result['attempts']==(3 if s==7651 else 2)
    with dest.open('x') as f:json.dump(result,f,sort_keys=True,indent=2)
    print(r.D,r.READY,r.SNAP,s,digest(result))
