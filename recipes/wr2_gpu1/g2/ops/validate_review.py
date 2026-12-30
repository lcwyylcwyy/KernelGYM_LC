from pause import *
from kernel.wr2_review import bank_spec,review_dataset
from kernel.bridge_grade import TASKS
from kernel.kernel_trainer import RLHFDataset
from transformers import AutoTokenizer
from types import SimpleNamespace
from kernel.ladder_switch import switched
from kernel.bridge_grade import SNAP
import torch
cfg=config()
p=cfg['data']
tok=AutoTokenizer.from_pretrained(cfg['actor_rollout_ref']['model']['path'],local_files_only=True)
orig=RLHFDataset(parquet_files=[str(D.parent/'wr2_both_r2/review.parquet')],tokenizer=tok,processor=None,prompt_key=p['prompt_key'],apply_chat_template=p['apply_chat_template'],truncation=p['truncation'],max_prompt_length=p['max_prompt_length'],return_raw_chat=p['return_raw_chat'],filter_overlong_prompts=False)
ds=review_dataset(SimpleNamespace(train_dataset=orig))
for i,r in enumerate(bank_spec()['rows']):
    if i<592:continue
    row=ds[i]
    src=row['reward_model']['ground_truth']
    h=hashlib.sha256(src.strip().encode()).hexdigest()
    t=TASKS[h]
    assert t['state']=='both' and h==r['meta']['ref'] and row['extra_info']['uuid']==r['uid']
    assert row['attention_mask'].sum()<=2048 and t['id']!=391006 and 1<=r['probe_score']<=11
    a,b=switched(src,src.replace('class Model(', 'class ModelNew('),SNAP,t)
    x,y={},{}
    exec(a,x)
    exec(b,y)
    torch.manual_seed(77)
    ref=x['Model']()
    torch.manual_seed(77)
    ans=y['ModelNew']()
    with torch.no_grad():
        for _ in range(6):
            u,=x['get_inputs']()
            torch.testing.assert_close(ref(u.clone()),ans(u.clone()))
    print(r['uid'],r['probe_score'])
print('review PASS',len(ds))

