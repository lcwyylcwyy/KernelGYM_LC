"""Pinned append-only review extension, active only in the new candidate copy."""
from kernel import wr2_review_base as old
from kernel.runnable_slot import active,require_compatible
from functools import lru_cache
import hashlib,json
ROOT=old.ROOT
starts,pull,seed_review=old.starts,old.pull,old.seed_review
initial=old.bank_spec
def digest(name):return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
@lru_cache(None)
def extended():
    doc=json.loads((ROOT/'review_plus.json').read_bytes())
    prev=initial()
    n=len(prev['rows'])
    assert n and doc['rows'][:n]==prev['rows'] and doc['lanes']==prev['lanes']
    assert digest('review_plus.parquet')==doc['sha256']
    assert len(doc['rows'])==len({x['uid'] for x in doc['rows']})==json.loads((ROOT/'special.json').read_bytes())['review_count']
    assert all(not r['eps_certified'] and r['lane']=='Wide' and r['family'] in ('Q5','X6','X7') for r in doc['rows'][n:])
    return doc
def bank_spec():
    return extended() if active() else initial()
old.bank_spec=bank_spec

class Review(old.Review):
    def __init__(self,state,step):
        require_compatible(state)
        if active() and state['bank']==initial()['sha256'] and state['bank']!=extended()['sha256']:
            n=len(initial()['rows'])
            assert len(state['scores'])==len(state['last'])==n
            tail=extended()['rows'][n:]
            state['scores'].extend(t['probe_score'] for t in tail)
            state['last'].extend([state['head']]*len(tail))
            state['bank']=extended()['sha256']
        super().__init__(state,step)
def review_dataset(trainer):
    if not active():return old.review_dataset(trainer)
    import copy,pandas as pd
    ds=copy.copy(trainer.train_dataset)
    ds.dataframe=pd.read_parquet(ROOT/'review_plus.parquet')
    assert len(ds.dataframe)==len(bank_spec()['rows'])
    return ds
