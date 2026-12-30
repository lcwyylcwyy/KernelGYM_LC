"""Observation only: one cumulative snapshot per prompt, not per inspection."""
from functools import lru_cache
import hashlib,json,os
from kernel.small_policy import RUN,ROOT
@lru_cache(maxsize=1)
def bank():
    raw=(ROOT/'wr2_bn_targets.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='37cd5f5ddc697c273c9abda9fa8e7f2c9549712bb5373161f311399a5ec0c93f':
        raise ValueError('unexpected BN reference metadata')
    return json.loads(raw)
def record(prompt,output,step,count):
    uid=prompt['uid']
    assert uid.isidentifier()
    folder=RUN/'audit_groups'
    folder.mkdir(exist_ok=True)
    dest=folder/f'{step}_{uid}.json'
    truth=prompt['batch'].non_tensor_batch['reward_model'][0]['ground_truth']
    ref=hashlib.sha256(truth.strip().encode()).hexdigest()
    row=dict(step=step,uid=uid,key=prompt['dataset_key'][0],ref=ref,n=count)
    row['review']='review_index' in prompt
    if row['review'] or ref in bank():
        ids=output.batch['responses'].detach().cpu().tolist()
        assert len(ids)==count
        row['tokens']=ids
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,separators=(',',':')))
    os.replace(tmp,dest)
