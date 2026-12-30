from pause import *
import pyarrow as pa,pyarrow.parquet as pq
from collections import Counter
import re
from transformers import AutoTokenizer
src=D.parent/'small_probe/runnable_candidates_20261226.json'
assert sha(src)=='4dd9323ca62ca76109b6092537117cdc8ee58d4338feddf9645de236066609e3'
items=readj(src)
assert len(items)==900
lanes=['Other','Matmul','Norm','Pool','ConvT','Conv','GN','Conv3d']
assert Counter(x['lane'] for x in items)==dict(zip(lanes,[545,82,69,68,54,40,24,18]))
val=Path('/mnt/data/lingc1/rl_correct/eval_cufix6500_rtxgpu1_shared_20261217/step6500/turn1_generations.jsonl')
def fp(src):return hashlib.sha256(src.strip().encode()).hexdigest()
refs={r['problem_id']:fp(r['reference_code']) for r in map(json.loads,val.open())}
assert len(refs)==100 and {11,15,33,39,41,52,72,73,77,84,97}<=refs.keys()
bank=readj(D/'review.json')['rows']
uids={x['uid'] for x in bank}
hashes={x['meta']['ref'] for x in bank}
bns={r['sha'] for r in readj(D.parent/'wr2_segments/inventory.json')}
indexed={x['uuid']:[] for x in items}
table=pq.ParquetFile(DATA)
collected=[]
pos=0
for b in table.iter_batches(512):
    indices=[]
    for i,uid in enumerate(b.column('extra_info').field('uuid').to_pylist()):
        if uid in indexed:
            indexed[uid].append(pos);indices.append(i);pos+=1
    if indices:collected.append(b.take(indices))
sample=pa.Table.from_batches(collected)
assert all(indexed.values())
print('uuid multiplicity',Counter(map(len,indexed.values())))
tok=AutoTokenizer.from_pretrained(config()['actor_rollout_ref']['model']['path'],local_files_only=True)
rows=[];keep=[];seen=set();excluded=[]
for t in items:
    u=t['uuid']
    choices=indexed[u]
    if len(choices)>1:
        choices=[j for j in choices if sample.slice(j,1).to_pylist()[0]['extra_info']['ops']==t['ops']]
        if len(choices)!=1:
            excluded.append([u,'ambiguous' if choices else 'ops mismatch']);continue
    i,=choices
    r=sample.slice(i,1).to_pylist()[0]
    code=r['reward_model']['ground_truth']
    if t['ops']!=r['extra_info']['ops']:
        excluded.append([u,'ops mismatch']);continue
    h=fp(code)
    reason=('eval' if h in refs.values() else 'review' if h in hashes or u in uids else
        'BN' if h in bns or re.search(r'\b(?:Sync)?BatchNorm[123]?d?\b',code) else 'duplicate' if h in seen else '')
    if reason:
        excluded.append([u,reason]);continue
    n=len(tok.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,enable_thinking=True,return_dict=False))
    assert 0<n<=2048,(n,u)
    rows.append(dict(uid=u,lane=t['lane'],sha=h,tokens=n))
    keep.append(i);seen.add(h)
out=D/'runnable.parquet'
pq.write_table(sample.take(keep),out,compression='zstd')
audit=dict(source=sha(src),lanes=lanes,rows=rows,excluded=excluded,sha=sha(out))
atomic(D/'runnable.json',audit)
print(len(rows),Counter(r['lane'] for r in rows),Counter(x[1] for x in excluded),max(r['tokens'] for r in rows))
