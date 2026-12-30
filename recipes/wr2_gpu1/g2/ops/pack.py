from pause import *
import pyarrow.parquet as pq, pyarrow as pa
base=D.parent/'wr2_both_r2'
old=R.with_name('wr2_after6950')
assert not (R/'driver_started.json').exists() and verified()==7000
rows=readj(HERE/'rows.json')
spec=readj(base/'review.json')
table=pq.read_table(base/'review.parquet')
new=[];include=[];results=[]
for t in rows:
    f=str(t['id'])+'.json'
    dest=HERE/'probe/scores'/f
    if not dest.exists():continue
    scores=readj(dest)
    answers=readj(HERE/'probe/answers'/f)
    assert len(scores)==len(answers)==16 and {x['sample'] for x in scores}==set(range(16))
    for x in scores:
        a=answers[x['sample']]
        assert x['answer_sha']==a['answer_sha']==hashlib.sha256(a['response'].encode()).hexdigest()
        assert a['ref_sha']==t['ref_sha'] and a['weights']==readj(old/'measure/step7000/model/export_verified.json')['model_sha256']
    n=sum(x['strict'] for x in scores)
    missing=sum(x['unresolved'] for x in scores)
    results.append([t['kind'],t['id'],n,missing])
    if missing or not 1<=n<=11:continue
    x=table.slice(591,1).to_pylist()[0]
    info=x['extra_info']
    uid='cuda_llm_easy_'+str(t['id'])
    info.update(uuid=uid,ops=json.dumps(['bn_bridge_'+t['kind']]))
    ref=t['reference']
    for msg in info['original_prompt']:
        msg['content']=msg['content'].replace(x['reward_model']['ground_truth'],ref)
    assert ref in info['original_prompt'][0]['content']
    x['prompt']=t['messages']
    x['reward_model']['ground_truth']=ref
    meta=dict(ref=t['ref_sha'],eps=t['eps'],momentum=t['momentum'],args=[],level=t['kind'],design=t['kind'])
    spec['rows'].append(dict(index=t['id'],uid=uid,lane='Wide',family=t['kind'],meta=meta,eps_certified=False,probe_score=n))
    new.append(x);include.append(t)
assert len(results)==24 or int((old/'checkpoints/bn_verified/LATEST').read_text())>=7047 or 'dry' in sys.argv
if new:
    assert 'dry' not in sys.argv
    spec['previous_bank']=spec['sha256']
    pq.write_table(pa.concat_tables([table,pa.Table.from_pylist(new,schema=table.schema)]),D/'review.parquet',compression='zstd')
    assert pq.read_table(D/'review.parquet').slice(0,592).equals(table)
    spec['sha256']=sha(D/'review.parquet')
    atomic(D/'review.json',spec)
    atomic(D/'extra_review_r2.json',include)
assert len(readj(D/'review.json')['rows'])==592+len(new)
atomic(HERE/'scores.json',results)
atomic(D/'pins.json',seal())
pin=sha(D/'pins.json')
atomic(HERE/'seal.sha',pin)
atomic(R/'launch_manifest.json',dict(pins_sha256=pin,config_sha256=sha(R/'resolved_config.json'),parent=str(old),origin=7000,target=10000))
sealed()
print('seal',pin,len(results),len(new))
