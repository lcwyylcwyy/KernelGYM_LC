from pause import *
from ssd_store import pin
import torch,copy,runpy
from kernel.kernel_trainer import HardPromptQueueScheduler
from kernel.wr2_review import Review,bank_spec
from kernel import bridge_grade as bg
from kernel.rewards.reward_client import KernelRewardClient
from tokenizers import Tokenizer
import pyarrow.parquet as pq
def replay(s):
    sealed()
    d=D
    original=D.parent/"wr2_both_r2"
    assert bg.ROOT==d
    old=runpy.run_path(str(original/'drkernel/kernel/wr2_review.py'))
    old['bank_spec'].__wrapped__.__globals__['ROOT']=original
    prev=old['bank_spec']()
    curr=bank_spec()
    assert curr['rows'][:592]==prev['rows']
    assert pq.read_table(d/'review.parquet').slice(0,592).equals(pq.read_table(original/'review.parquet'))
    assert sha(d/'drkernel/kernel/staged_collection.py')==sha(original/'drkernel/kernel/staged_collection.py')
    assert sha(d/'drkernel/kernel/rewards/reward_client.py')==sha(original/'drkernel/kernel/rewards/reward_client.py')
    with pin(s) as p:
        q=HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
        q.load(str(p/QUEUE),s)
        raw=torch.load(p/QUEUE,map_location='cpu',weights_only=False)
        data=torch.load(p/'data.pt',map_location='cpu',weights_only=False)
        assert raw['wr2_review']==q.wr2_review
        for k in ('hard_batches','pending_fresh_batches'):
            def desc(x):
                return (q._batch_key(x.get('batch_dict',x)),x.get('deferral_count'),x.get('retry_after_step'))
            assert list(map(desc,raw[k]))==list(map(desc,q.state_dict(s)[k]))
        a,b=loader(),loader()
        for m in (a,b):m.load_state_dict(copy.deepcopy(data))
        i,j=iter(a),iter(b)
        for _ in range(16):assert next(i).tolist()==next(j).tolist()
        left=copy.deepcopy(q.wr2_review)
        right=copy.deepcopy(left)
        before=copy.deepcopy(left)
        Review(right,s+1)
        for k in ('head','rotate','version'):assert right[k]==before[k]
        for k in ('scores','last'):assert right[k][:592]==before[k]
        # Compare the same bank before and after restart; keep the new rows as a separate treatment.
        from unittest.mock import patch
        with patch('kernel.wr2_review.bank_spec',return_value=prev):
            for t in range(s+1,s+33):
                orig=old['Review'](left,t)
                now=Review(q.wr2_review,t)
                assert [orig.propose() for _ in range(6)]==[now.propose() for _ in range(6)]
                assert left==q.wr2_review
        reloaded=copy.deepcopy(right)
        for t in range(s+1,s+33):
            x,y=Review(right,t),Review(reloaded,t)
            assert [x.propose() for _ in range(6)]==[y.propose() for _ in range(6)]
            assert right==reloaded
        proof=dict(step=s,head=before['head'],cursor=data['_num_yielded'],hard=q.hard_count,pending=q.pending_fresh_count,
            next_indices=64,same_bank_proposals=96,extended_replay=96,rows=len(curr['rows']),queue_sha=sha(p/QUEUE))
        atomic(HERE/f'replay_{s}.json',proof)
        print(proof,flush=True)
        return proof
if __name__=='__main__':replay(verified())

