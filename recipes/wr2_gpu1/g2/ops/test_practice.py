"""Exercise the production descriptors and queue with CPU stubbed responses."""
from pause import *
from types import SimpleNamespace as Obj
import numpy as np,torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl_patch.utils.dataset.rl_dataset import collate_fn
from kernel import kernel_trainer as kt,wr2_bn_measure as measure
from kernel.wr2_review import review_dataset,seed_review,bank_spec,starts
from kernel.bridge_grade import TASKS,fingerprint
import pyarrow as pa,pyarrow.parquet as pq
assert not os.environ['CUDA_VISIBLE_DEVICES']
from kernel.runnable_slot import Practice,spec,dataset,failure_count
from kernel.wr2_review import Review
from ssd_store import pin
import copy,runpy
from unittest.mock import patch
assert not os.environ['CUDA_VISIBLE_DEVICES']
base=D.parent/'wr2_both_r2'
old=runpy.run_path(str(base/'drkernel/kernel/wr2_review.py'))
old['bank_spec'].__wrapped__.__globals__['ROOT']=base
legacy=old['bank_spec']()
before=spec()
def results(success,fail,issue=None):
    out=[dict(success=i<success,runnable=i<16-fail,stage_correctness_eligible=True,stage_progress=float(i%2),infrastructure_failure=False) for i in range(16)]
    if issue:out[-1].update(issue)
    return out
for issue in [dict(status='cancelled'),dict(error='CUDA out of memory'),dict(error='OOM'),dict(infrastructure_failure=True),dict(status='timeout'),dict(unresolved=True),dict(runnable=None)]:
    assert failure_count(results(2,3,issue))==(2,1)
for good,bad,ok,wait in [(0,2,0,100),(0,6,0,100),(1,3,1,0),(11,3,1,0),(12,3,0,200),(5,2,0,200)]:
    state={}
    slot=Practice(state,7011)
    i=slot.propose()
    assert slot.assess(i,dict(output_samples=16,masked_samples=0,clean_correct_samples=good),True,results(good,bad))==ok
    assert slot.s['until'][i]==7011+wait
    slot.s['until']=[99999]*len(slot.rows)
    slot.s['until'][i]=7011+wait
    if wait:
        assert Practice(state,7011+wait-2).propose() is None
        assert Practice(state,7011+wait).propose()==i
s={}
indices=[]
for step in [7011,7013,7015]:
    slot=Practice(s,step)
    indices.extend(slot.propose() for _ in range(4))
    assert slot.propose() is None
assert [slot.rows[i]['lane'] for i in indices]==(slot.lanes*2)[:12] and len(set(indices))==12
slot.s['last']=[100]*len(slot.rows)
slot.s['rotate']=0
slot.s['last'][indices[0]]=2
assert Practice(s,7017).propose()==indices[0]
class Stub:
    def set_keep_warm(self,*a):pass
    def wake_up(self):pass
    def sleep(self):pass
    def generate_sequences(self,req):
        ref=fingerprint(req.non_tensor_batch['reward_model'][0]['ground_truth'])
        review=ref in lookup or ref in practice
        n=req.meta_info['n']
        assert n==16
        uid=req.non_tensor_batch['uid'][0]
        if review:assert req.meta_info['rollout_retry_attempt']==1
        if ref in lookup:assert TASKS[ref]['state']=='both'
        stats=results(self.score,self.bad,self.issue) if review else results(3,0)
        return kt.DataProto.from_single_dict(dict(responses=torch.ones((n,2),dtype=torch.long),
            response_mask=torch.ones((n,2),dtype=torch.long),uid=np.array([uid]*n,dtype=object),
            reward_extra_info=np.array(stats,dtype=object)))
with tempfile.TemporaryDirectory(dir=D) as tmp:
    folder=Path(tmp)
    measure.RUN=folder
    cfg=OmegaConf.create(config())
    cfg.rejection_sampling.staged_collection_trace=str(folder/'trace.jsonl')
    tok=AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path,local_files_only=True)
    source=next(pq.ParquetFile(DATA).iter_batches(64))
    pq.write_table(pa.Table.from_batches([source]),folder/'tiny.parquet')
    params=cfg.data
    train=kt.RLHFDataset(parquet_files=[str(folder/'tiny.parquet')],tokenizer=tok,processor=None,
        prompt_key=params.prompt_key,apply_chat_template=params.apply_chat_template,
        truncation=params.truncation,max_prompt_length=params.max_prompt_length,
        return_raw_chat=params.return_raw_chat,filter_overlong_prompts=False)
    q=kt.HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
    spec=bank_spec()
    lookup={x['meta']['ref'] for x in spec['rows']}
    practice={r['sha'] for r in before['rows']}
    orig=C.with_name('checkpoints')
    for c in (C,R.with_name('wr2_after6950')/'checkpoints'):
        step=int((c/'bn_verified/LATEST').read_text())
        with pin(step,c) as checkpoint:
            q.load(str(checkpoint/QUEUE),step)
            cursor=torch.load(checkpoint/'data.pt',map_location='cpu',weights_only=False)
            snap=torch.load(checkpoint/QUEUE,map_location='cpu',weights_only=False)
        assert q.wr2_review==snap['wr2_review'] and q.hard_count==len(snap['hard_batches'])
        assert q.pending_fresh_count==len(snap['pending_fresh_batches'])
        oldq=copy.deepcopy(q);newq=copy.deepcopy(q)
        a=loader();b=loader()
        for d in (a,b):d.load_state_dict(copy.deepcopy(cursor))
        ai=iter(a);bi=iter(b)
        assert [next(ai).tolist() for _ in range(16)]==[next(bi).tolist() for _ in range(16)]
        with patch.dict(os.environ,WR2_RUNNABLE='0'),patch('kernel.wr2_review.bank_spec',return_value=legacy):
            for z in range(step+1,step+33):
                x=old['Review'](oldq.wr2_review,z);y=Review(newq.wr2_review,z)
                assert [x.propose() for _ in range(6)]==[y.propose() for _ in range(6)]
                assert oldq.wr2_review==newq.wr2_review
        Review(q.wr2_review,step+1)
        slot=Practice(q.wr2_review,step+1 if step%2==0 else step+2)
        slot.propose()
        q.save(str(folder/'q.pt'),step)
        restored=kt.HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
        restored.load(str(folder/'q.pt'),step)
        assert restored.wr2_review==q.wr2_review and restored.hard_count==q.hard_count
        assert restored.pending_fresh_count==q.pending_fresh_count
        for z in range(step+1,step+9):
            cls=Practice if z%2 else Review
            assert cls(q.wr2_review,z).propose()==cls(restored.wr2_review,z).propose()
        print('migration',step,'head',q.wr2_review['head'],'hard',q.hard_count,'pending',q.pending_fresh_count)
    stub=Stub()
    t=Obj(config=cfg,async_rollout_manager=stub,train_dataset=train,train_dataloader=Obj(collate_fn=collate_fn),_hard_prompt_scheduler=q)
    t._review_dataset=review_dataset(t)
    t._practice_dataset=dataset(t)
    for i,r in enumerate(before['rows']):
        x=t._practice_dataset[i]
        assert x['extra_info']['uuid']==r['uid'] and fingerprint(x['reward_model']['ground_truth'])==r['sha']
    q=kt.HardPromptQueueScheduler(500,retry_hard_prompts=False,max_hard_attempts_per_effective_step=1)
    t._hard_prompt_scheduler=q
    q.wr2_review=copy.deepcopy(snap['wr2_review'])
    Review(q.wr2_review,7011)
    it=iter(collate_fn([train[j] for j in range(i,i+4)]) for i in range(0,64,4))
    stream=starts(q,it,lambda:t.global_steps,kt.slice_prompt_batch_dict)
    expected=[]
    for step,(stub.score,stub.bad,stub.issue) in enumerate([(0,5,None),(1,0,None),(11,3,None),(0,4,None),(12,3,None),(2,0,None),(6,2,None),(4,0,dict(infrastructure_failure=True)),(5,3,dict(error='out of memory')),(3,0,None),(4,4,None)],7011):
        t.global_steps=step
        os.environ['WR2_RUNNABLE']='0' if step==7021 else '1'
        source,_,_=next(stream)
        batch=kt.DataProto.from_single_dict(source)
        batch.non_tensor_batch['uid']=np.array([f'batch_{step}_example_{i}' for i in range(len(batch.batch))],dtype=object)
        keys=['raw_prompt_ids','uid']+(['raw_prompt'] if params.return_raw_chat else [])
        gen=batch.pop(batch_keys=['input_ids','attention_mask','position_ids'],non_tensor_batch_keys=keys)
        batch.non_tensor_batch['uid']=gen.non_tensor_batch['uid']
        for name in ['reward_model','data_source']:gen.non_tensor_batch[name]=batch.non_tensor_batch[name]
        b,out,counts=kt.RayKernelTrainer._collect_staged_prompt_groups(t,source,batch,gen,it,4)
        ok=int(not stub.issue and 1<=stub.score<=11 and (not step%2 or stub.bad>=3) and step!=7021)
        attempts=(0 if step==7021 else 1 if ok else 4 if step%2 else 6)
        assert (counts['review_proposed'],counts['review_admitted'])==(attempts,ok),(step,counts)
        assert not q.pending_fresh_count or q.pending_fresh_count==1
        assert counts['attempts']==counts['prompts'] and counts['candidates']==16*counts['attempts']
        assert len(b.batch)==4 and len(out.batch)==64 and not q.hard_count
        for extra in b.non_tensor_batch['extra_info'][:4-ok]:
            assert extra['uuid']==train[len(expected)]['extra_info']['uuid']
            expected.append(extra['uuid'])
    events=list(map(json.loads,(folder/'trace.jsonl').open()))
    assert not any(r['bn_review'] and r['runnable_practice'] for r in events)
    assert all(r['policy_step']%2 for r in events if r['runnable_practice'])
    assert all(not r['policy_step']%2 for r in events if r['bn_review'])
    print('PASS 11 real collector steps, fresh order',len(expected), 'practice rows',len(practice))
