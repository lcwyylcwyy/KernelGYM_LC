"""Join service task to the interrupted group by SHA of stripped reference and service ID."""
from observe import *
from collections import defaultdict,Counter
import glob
A=P('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_after6950/interrupted_7631_idle_f7a727eb402500f10ef1')
def entries(path):
    return [json.loads(l) for l in path.open() if l.strip()]
def window():
    by=defaultdict(list)
    for p in (A/'audit_groups').glob('*.json'):
        g=json.loads(p.read_text());by[g['ref']].append(g)
    trace=json.loads(next((A/'format_traces').glob('*.json')).read_text())['records']
    pipeline=[]
    with (A/'candidate_pipeline.jsonl').open('rb') as f:
        f.seek(-2000000,2);f.readline()
        for l in f:
            r=json.loads(l)
            if r['policy_step']==7631 and r['event']=='evaluation_finish':pipeline.append(r)
    rows=[]
    for w,p,gpu in (l.split() for l in (POOL/'workers.tsv').read_text().splitlines()):
        assert gpu==GPU
        with (POOL/(w+'.log')).open('rb') as f:
            for l in f:
                if not l.startswith(b'2026-12-30 02:3'):continue
                m=re.search(rb'kernelgym\.worker: Worker '+w.encode()+rb' (completed|failed) task (parallel_task_\w+_kernel)',l)
                if not m:continue
                ts=l[:23].decode()
                if not '02:31:00'<=ts[11:19]<'02:37:00':continue
                t=m.group(2).decode()
                in3='02:32:31,000'<=ts[11:]<='02:35:31,000'
                a,finish,worker=taskdata(t)
                assert not worker or worker==w
                assert abs((datetime.datetime.fromisoformat(ts.replace(',','.'))-datetime.datetime.fromisoformat(finish)).total_seconds())<4
                ref=sha(a['reference_code'].strip())
                groups=by[ref]
                keys={g['key'] for g in groups}
                if not in3 and 'cuda_llm_273239' not in keys:continue
                assert a['kernel_code'] and a['reference_code']
                assert not a['run_performance'] and a['timeout']==150 and a['stage_write_credit'] and a['bn_input_probe']
                matches=[z['response_sha256'] for z in trace if a['kernel_code'].strip() in z['response'] and z['uid'] in [g['uid'] for g in groups]]
                raw=db.hget(PREFIX+'result:'+t,'result')
                result=json.loads(raw) if raw else None
                if result:assert result['task_id']==t
                item=dict(task=t,worker=w,completed=ts,in_window=in3,rows=sorted(keys),uids=[g['uid'] for g in groups],
                          ref=ref,kernel_sha=sha(a['kernel_code']),trace_matches=matches,data=a,result=result)
                rows.append(item)
    rows.sort(key=lambda x:x['completed'])
    assert len(set(r['task'] for r in rows))==len(rows)
    print('service',len(rows),'in window',sum(r['in_window'] for r in rows),'verdicts',sum(bool(r['result']) for r in rows))
    print('groups in audit',[(g['key'],g['n'],sum(a['prompt_uid']==g['uid'] for a in pipeline)) for gg in by.values() for g in gg])
    print('service groups',Counter(tuple(r['rows']) for r in rows),'matched full generated responses',sum(bool(r['trace_matches']) for r in rows))
    for item in rows: print(item['task'],item['completed'],item['rows'],item['worker'][15],len(item['data']['kernel_code']),str((item['result'] or {}).get('correctness')))
    with (D/'real.jsonl').open('x') as out:
        for item in rows:print(json.dumps(item,sort_keys=True),file=out)
    with (D/'pipeline7631.json').open('x') as out:json.dump(pipeline,out)
if __name__=='__main__':window()
