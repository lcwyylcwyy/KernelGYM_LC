"""Read a legacy or extended WR2 checkpoint without changing any persisted state."""
import copy
from replay import HardPromptQueueScheduler, Review, bank_spec, torch, loader, QUEUE
from kernel.runnable_slot import Practice, check_saved, active
from kernel.wr2_review import initial

def check_copy(cp,s,legacy_only=False):
    assert __debug__ and active()
    raw=torch.load(cp/QUEUE,map_location='cpu',weights_only=False)
    data=torch.load(cp/'data.pt',map_location='cpu',weights_only=False)
    q=HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
    q.load(str(cp/QUEUE),s)
    assert raw['global_step']==s and q.wr2_review==raw['wr2_review']
    for key in ('hard_batches','pending_fresh_batches'):
        def desc(e):
            return q._batch_key(e.get('batch_dict',e)),e.get('deferral_count'),e.get('retry_after_step')
        assert list(map(desc,raw[key]))==list(map(desc,q.state_dict(s)[key]))
    a,b=loader(),loader()
    for d in (a,b):d.load_state_dict(copy.deepcopy(data))
    i,j=iter(a),iter(b)
    ids=[int(x) for _ in range(16) for x in next(i)]
    assert ids==[int(x) for _ in range(16) for x in next(j)] and len(ids)==64
    left=copy.deepcopy(raw['wr2_review'])
    right=copy.deepcopy(q.wr2_review)
    legacy=left['bank']==initial()['sha256']
    if legacy_only:assert legacy
    if legacy:
        assert 'special_v1' not in left['runnable']
    else:
        check_saved(left,s)
    count=len(bank_spec()['rows'])
    for state in (left,right):
        Review(state,s+1)
        check_saved(state,s)
        assert len(state['scores'])==count
    for step in range(s+1,s+33):
        for state in (left,right):
            slot=Review(state,step)
            if step%2:slot=Practice(state,step)
            for k in range(4 if step%2 else 6):
                idx=slot.propose()
                if idx is None:break
                stats=dict(output_samples=16,masked_samples=0,clean_correct_samples=0)
                if step%2:
                    assert not slot.assess(idx,stats,False,[dict(runnable=True)]*16)
                else:slot.observe(idx,stats,False)
            check_saved(state,step)
        assert left==right
    return dict(step=s,legacy=legacy,rows=count,ids=ids,steps=32,head=raw['wr2_review']['head'])
