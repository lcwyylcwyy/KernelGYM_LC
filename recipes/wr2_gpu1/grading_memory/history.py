"""Enrich the passive sample by matching reference code, not by task sequence."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from observe import D,POOL,R,sha,taskdata,describe
samples=list(map(json.loads,(D/'observed_idle.jsonl').read_text().splitlines()))
index={}
for step in range(7631,7641):
    for p in (R/'audit_groups').glob(str(step)+'_*.json'):
        a=json.loads(p.read_bytes())
        index.setdefault(a['ref'],set()).add((step,a['key']))
chain={}
for w in {r['worker'] for r in samples}:
    seq=[]
    with (POOL/(w+'.log')).open('rb') as f:
        for l in f:
            if not l.startswith(b'2026-12-30 06:'):continue
            if b'Starting persistent worker' in l:seq=[]
            m=re.search(rb'kernelgym.worker: Worker \w+ processing task (\S+)',l)
            if m:
                task=m[1].decode()
                seq.append(task)
                chain[task]=seq.copy()
for r in samples:
    r['history']=[]
    for t in chain[r['task']]:
        a,ts,w=taskdata(t)
        ref=a['reference_code']
        h=sha(ref.strip())
        rows=sorted(index.get(h,()))
        r['history'].append(dict(task=t,ref=h,rows=rows,op=describe(ref)))
    last=r['history'][-1]
    assert r['ref']==last['ref'] and last['task']==r['task']
    r['rows']=last['rows']
    print(r['log_time'][11:],r['pid'],r['MiB'],r['task'][14:20],[(i['rows'] or i['op'][:2]) for i in r['history']],r['operators'][:4])
with (D/sys.argv[1]).open('x') as f:
    for r in samples:print(json.dumps(r),file=f)
