"""Passive GPU1 samples. Never import the service; no HTTP posts and no Redis writes."""
import ast,os,re,sys,json,hashlib,subprocess,time,datetime
from pathlib import Path as P
import redis
D=P(__file__).resolve().parent
POOL=P('/home/lingc1/training_runs/rl_profiler_split_20261124/correct_g1wd_261221_bnd')
R=P('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_after6950')
GPU='GPU-c3f56bd5-f39b-9469-eece-14dad2a09604'
PREFIX='rlsplit_correct_g1wd_261221_bnd:'
db=redis.Redis(host='127.0.0.1',db=0,socket_timeout=2,socket_connect_timeout=2)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def describe(code):
    try:
        ops=[ast.unparse(n.func) for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Call)]
        return list(dict.fromkeys(op for op in ops if op not in ('super','super().__init__','torch.randn','torch.rand','torch.randint','torch.zeros','torch.ones')))[:18]
    except Exception:return []
def taskdata(t):
    key=PREFIX+'task:'+t
    raw,completed,w=db.hmget(key,'data','completed_at','assigned_worker')
    a=json.loads(raw)
    assert a['task_id']==t
    return a,completed.decode(),w.decode()
def lookup(h):
    step=int((R/'checkpoints/bn_verified/LATEST').read_text())
    found=set()
    for s in range(step+2,step-3,-1):
        for p in (R/'audit_groups').glob(str(s)+'_*.json'):
            a=json.loads(p.read_text())
            if a['ref']==h:found.add((s,a['key']))
    return sorted(found,reverse=True)
def pidfor(w,p):
    parent=P('/proc')/p
    assert w.encode() in (parent/'cmdline').read_bytes().split(b'\0')
    cids={q for path in (parent/'task').glob('*/children') for q in path.read_text().split()}
    ids=[q for q in cids if b'--multiprocessing-fork' in (P('/proc')/q/'cmdline').read_bytes().split(b'\0')]
    if len(ids)!=1:return
    child=P('/proc')/ids[0]
    if (child/'wchan').read_text().strip() not in ('pipe_read','anon_pipe_read'):return
    return int(ids[0])
def last(w):
    path=POOL/(w+'.log')
    with path.open('rb') as f:
        f.seek(max(0,f.seek(0,2)-300000))
        lines=f.read()
    matched=re.findall(rb'(?m)^([0-9-]+ [0-9:,]+).*?kernelgym\.worker: Worker '+w.encode()+rb' (processing|completed|failed) task (\S+)',lines)
    if not matched or matched[-1][1]==b'processing':return
    return matched[-1][0].decode(),matched[-1][2].decode().rstrip(':')
def main():
    assert os.nice(0)==19
    manifest=(POOL/'workers.tsv').read_text()
    rows=[l.split() for l in manifest.splitlines()]
    assert len(rows)==10 and all(g==GPU for w,p,g in rows)
    out=D/'observed_idle.jsonl'
    seen={(r['pid'],r['task']) for r in map(json.loads,out.open())} if out.exists() else set()
    start=time.monotonic()
    tick=0
    while time.monotonic()<start+7200 and len(seen)<10:
        assert (POOL/'workers.tsv').read_text()==manifest
        data=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],timeout=4,text=True)
        mem=dict(tuple(map(int,l.split(','))) for l in data.splitlines())
        tick+=1
        for w,p,_ in rows:
            try:
                pid=pidfor(w,p)
                if (mem.get(pid,0)-1)*1048576<=1200000000:continue
                event=last(w)
                if not event or (pid,event[1]) in seen:continue
                ts,t=event
                a,finish,worker=taskdata(t)
                if worker and w!=worker:continue
                if abs((datetime.datetime.fromisoformat(ts.replace(',','.'))-datetime.datetime.fromisoformat(finish)).total_seconds())>3:continue
                ref=a['reference_code']
                digest=sha(ref.strip())
                matches=lookup(digest)
                if pidfor(w,p)!=pid or last(w)!=event:continue
                r=dict(time=time.time(),tick=tick,pid=pid,worker=w,MiB=mem[pid],task=t,finished=finish,
                       log_time=ts,ref=digest,rows=matches,operators=describe(ref))
                with out.open('a') as f:print(json.dumps(r),file=f)
                print(time.ctime(),pid,mem[pid],t,matches,r['operators'][:4],flush=True)
                seen.add((pid,t))
                if len(seen)==10:break
            except (OSError,ValueError,TypeError,redis.RedisError) as e:
                print(w,type(e).__name__,str(e)[:90],flush=True)
        if tick%12==1:print('tick',tick,'n',len(seen),time.ctime(),flush=True)
        time.sleep(max(0,min(start+7200,start+5*tick)-time.monotonic()))
    print('finished',tick,len(seen),time.ctime(),flush=True)
if __name__=='__main__':main()
