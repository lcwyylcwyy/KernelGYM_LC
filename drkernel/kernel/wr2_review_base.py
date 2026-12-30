"""A side lane, never a new index in the shuffled WR2 dataset."""
import hashlib,json
from functools import lru_cache
from kernel.small_policy import ROOT

@lru_cache(maxsize=1)
def bank_spec():
    spec=json.loads((ROOT/'review.json').read_bytes())
    assert hashlib.sha256((ROOT/'review.parquet').read_bytes()).hexdigest()==spec['sha256']
    assert 592<=len(spec['rows'])==len({x['uid'] for x in spec['rows']})<=616
    assert spec['lanes']==['Linear','Conv2d','ConvTranspose2d','Conv3d','ConvTranspose3d','T5','Wide']
    assert all(x['eps_certified']==(x['lane'] not in ('T5','Wide')) for x in spec['rows'])
    return spec

def seed_review(cursor,source):
    spec=bank_spec()
    rows=spec['rows']
    assert hashlib.sha256(source).hexdigest()==cursor['bridge_v1']
    assert hashlib.sha256(source[:spec['prefix_bytes']]).hexdigest()==spec['prefix']
    tags=list(map(json.loads,source.splitlines()))
    assert all(tags[x['index']]['uuid']==x['uid'] for x in rows)
    return dict(version=1,bank=spec['sha256'],head=0,rotate=0,
                scores=[cursor['score'].get(x['index']) for x in rows],
                last=[cursor['last'].get(x['index'],(-1,-1))[1]-cursor['head'] for x in rows])

class Review:
    def __init__(self,state,step):
        spec=bank_spec()
        self.rows=spec['rows']
        self.lanes=spec['lanes']
        self.s=state
        if state['bank']==spec.get('previous_bank') and len(spec['rows'])>592:
            assert len(state['scores'])==len(state['last'])==592
            state['scores'].extend(x['probe_score'] for x in self.rows[592:])
            state['last'].extend([state['head']]*(len(self.rows)-592))
            state['bank']=spec['sha256']
        assert state['version']==1 and state['bank']==spec['sha256']
        assert len(state['last'])==len(state['scores'])==len(self.rows)
        self.step=step
        self.seen=set()
        self.accepted=0

    def propose(self):
        if self.step%2 or self.accepted or len(self.seen)>=6:return None
        def priority(i):
            score=self.s['scores'][i]
            lane=self.lanes.index(self.rows[i]['lane'])
            return ((lane-self.s['rotate'])%len(self.lanes),
                    not (score is not None and 1<=score<=11),self.s['last'][i],i)
        i=min((i for i in range(len(self.rows)) if i not in self.seen),key=priority)
        self.seen.add(i)
        self.s['rotate']=(self.lanes.index(self.rows[i]['lane'])+1)%len(self.lanes)
        self.s['head']+=1
        self.s['last'][i]=self.s['head']
        return i

    def observe(self,i,stats,accepted):
        assert i in self.seen and not self.accepted
        if stats['output_samples']==16 and not stats['masked_samples']:
            self.s['scores'][i]=stats['clean_correct_samples']
        if accepted:
            assert stats['output_samples']==16 and not stats['masked_samples'] and 1<=stats['clean_correct_samples']<=11
            self.accepted=1

def review_dataset(trainer):
    # Identical tokenizer, template and truncation as WR2, no RNG or sampler for review.
    import copy,pandas as pd
    ds=copy.copy(trainer.train_dataset)
    ds.dataframe=pd.read_parquet(ROOT/'review.parquet')
    assert len(ds)==len(bank_spec()['rows'])
    return ds

def pull(queue,iterator,step,limit,slice_batch):
    if not queue.pending_fresh_count:
        batch=next(iterator,None)
        if batch is None:return None
        queue.add_fresh(batch)
    source,count,hard=queue.pop_next(step)
    assert not hard
    size=len(queue._batch_key(source))
    if size>limit:
        queue._pending_fresh_batches.appendleft(slice_batch(source,list(range(limit,size))))
        source=slice_batch(source,list(range(limit)))
    return source,count,hard

def starts(queue,iterator,step,slice_batch):
    # Consume the previous partial batch before asking the dataloader for another one.
    while True:
        current=step()
        from kernel.runnable_slot import enabled
        triple=pull(queue,iterator,current,3 if current%2==0 or enabled() else 4,slice_batch)
        if triple is None:return
        yield triple
