"""Frozen step 7631 service controls. The submitter is supplied by the approved swap only."""
import asyncio, ast, hashlib, json, time
from pathlib import Path
from typing import Any
import httpx
D=Path(__file__).resolve().parent
FROZEN=D/'real.jsonl'
ENDPOINT='http://127.0.0.1:18277'
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def records():
    rows=[json.loads(l) for l in FROZEN.read_text().splitlines()]
    assert len(rows)==len({x['task'] for x in rows})==45
    assert sum(x['in_window'] for x in rows)==42
    assert sum(x['rows']==['cuda_llm_273239'] for x in rows)==16
    for x in rows:
        a=x['data']
        assert a['task_id']==x['result']['task_id']==x['task']
        assert a['base_task_id']+'_kernel'==a['task_id']
        assert sha(a['kernel_code'])==x['kernel_sha'] and sha(a['reference_code'].strip())==x['ref']
        assert a['bn_input_probe'] and a['stage_write_credit'] and a['run_correctness']
        assert a['timeout']==150 and a['num_correct_trials']==5
        assert not any(a[k] for k in ('enable_profiling','measure_performance','run_performance'))
    return rows
def request(row,tag):
    a=row['data']
    assert a['task_type']=='kernel_evaluation' and a['device']=='cuda:0'
    payload={k:v for k,v in a.items() if k not in ('base_task_id','device','task_type')}
    # EvaluationRequest with is_valid=True strips the two training flags.
    payload.update(task_id=tag,force_refresh=True,is_valid=False,detect_decoy_kernel=True,
                   verbose_errors=True,reference_backend='torch_compile')
    return payload

def verdict(r):
    m=r.get('metadata') or {}
    c=m.get('triton_semantic_coverage') or {}
    stage=m.get('stage_validation') or {}
    ok=r['correctness'] and not r.get('decoy_kernel') and m.get('decoy_verdict')=='verified_clean'
    return dict(status=r['status'],error=r.get('error_code'),compiled=r['compiled'],
        correct=r['correctness'],runnable=m.get('triton_audit_runnable'),decoy=r.get('decoy_kernel'),
        audit=m.get('decoy_verdict'),disposition=m.get('training_disposition'),semantic=c.get('passes_threshold'),
        op=c.get('op_coverage'),byte=c.get('byte_coverage'),write=m.get('stage_write_credit'),
        stage_eligible=stage.get('reward_eligible'),stage_supported=stage.get('supported'),
        clean_audit=bool(ok and c.get('passes_threshold')),
        strict=bool(ok and min(c.get('op_coverage') or 0,c.get('byte_coverage') or 0)>=.95))

async def compare(job,n,send):
    base=records()
    if n==2:
        bad=json.loads((job/'real_diff1.json').read_bytes())
        base=[r for r in base if r['task'] in bad]
        assert len(base)==len(bad)>0
    else:assert n==1
    lock=asyncio.Semaphore(10)
    dest=job/f'real{n}'
    dest.mkdir()
    diff={}
    async def one(i,row):
        tag=f'gm7631_{job.name[-13:]}_{n}_{i:02d}'
        async with lock:
            actual,result=await send(request(row,tag))
        assert result['task_id']==actual['task_id']==tag+'_kernel'
        assert actual['base_task_id']==tag
        assert dict(actual,task_id=row['task'],base_task_id=row['data']['base_task_id'])==row['data']
        old,new=verdict(row['result']),verdict(result)
        with (dest/(tag+'.json')).open('x') as f:
            json.dump(dict(original=row['task'],before=old,after=new,result=result),f)
        # A stored timeout supplies a memory control, not a verdict to reproduce.
        if old['error']!='TIMEOUT_ERROR' and old!=new:
            diff[row['task']]=dict(before=old,after=new)
    await asyncio.gather(*(one(i,row) for i,row in enumerate(base)))
    with (job/f'real_diff{n}.json').open('x') as f:json.dump(diff,f,indent=2)
    print('real 7631',n,'checked',len(base),'different',len(diff),flush=True)

async def run(job,n):
    from observe import db,PREFIX
    from panel import harness,tree
    # Use the identical HTTP submit/recovery functions, without the harness CLI.
    ns=dict(globals())
    functions=[a for a in tree.body if isinstance(a,ast.AsyncFunctionDef)
               and a.name in ('submit_and_poll','recover_result')]
    assert len(functions)==2
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(harness),'exec'),ns)
    async with httpx.AsyncClient(trust_env=False,timeout=1200) as client:
        async def send(payload):
            task=payload['task_id']+'_kernel'
            a,b=PREFIX+'task:'+task,PREFIX+'result:'+task
            assert not db.exists(a,b)
            await ns['submit_and_poll'](client,ENDPOINT,payload,client_timeout=1200,max_retries=1)
            # Compare worker verdict to worker verdict, not to a workflow-translated error.
            return json.loads(db.hget(a,'data')),json.loads(db.hget(b,'result'))
        await compare(job,n,send)
