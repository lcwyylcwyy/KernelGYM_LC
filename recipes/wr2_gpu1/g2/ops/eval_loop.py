"""WR2 GPU1-only asynchronous milestones. Never modifies the source run."""
from pause import *
from switch import exclusive
import serial_eval as se
from serial_eval import kb,measure
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp,traceback
from collections import Counter
ROOT=HERE/'measure'
OLD7000=R/'measure/step7000/kb'
def free():
    g=int(sp.check_output(['nvidia-smi','-i',GPU,'--query-gpu=memory.free','--format=csv,noheader,nounits'],timeout=10))
    h=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
    return g,h

def stable():
    count=0
    while count<3:
        gpu,ram=free()
        count=count+1 if gpu>=49152 and ram>=24576 else 0
        if count<3:time.sleep(5 if count else 15)
    print(time.ctime(),'stable',gpu,ram,flush=True)

def validate(items):
    base=kb.records(kb.BASE/'step6500/turn1_generations.jsonl')
    assert set(items)==set(base) and len(items)==800
    for k,q in items.items():
        assert q['thinking_enabled'] and hashlib.sha256(q['response'].encode()).hexdigest()==q['response_sha256']
        assert all(q[f]==base[k][f] for f in ('prompt_sha256','reference_code','problem_id','sample_id'))
    ev={k:kb.eval_copy(q) for k,q in items.items() if q['problem_id'] in kb.BN}
    assert len(ev)==88
    return dict(train=items,eval=ev)

def existing(root,mode,items):
    data={}
    for label in ['first','oom_serial','timeout_serial']:
        p=root/mode/label/'evaluations.jsonl'
        if p.exists():
            part=kb.records(p)
            se.check_pairs(items,part)
            data.update(part)
    return data

def working(s):
    return HERE/f'eval{s}'

def gated(command,log):
    from fcntl import flock,LOCK_EX
    with (ROOT/'generation.lock').open('a') as lock:
        flock(lock,LOCK_EX)
        stable()
        measure.call(command,log,gpu=True)

def stream(s,root):
    # Fixed input partitions survive retries regardless of output order.
    source=root/'turn1_generations.jsonl'
    base=kb.records(kb.BASE/'step6500/turn1_generations.jsonl')
    order=sorted(base)
    assert len(order)==800
    data={}
    jobs=[]
    pos=0
    with ThreadPoolExecutor(1) as gen,ThreadPoolExecutor(2) as grading:
        future=gen.submit(kb.generate,s,root)
        while pos<800:
            finished=future.done()
            if finished:
                records=future.result()
            elif source.exists():
                with source.open('rb') as f:
                    raw=f.read()
                rows=[json.loads(line) for line in raw.split(b'\n')[:-1]]
                records={(x['dataset_index'],x['sample_id']):x for x in rows}
                assert len(records)==len(rows)
            else:records={}
            keys=order[pos:pos+40]
            if not records.keys()>=set(keys):
                assert not finished,'incomplete generation'
                time.sleep(3)
                continue
            block={k:records[k] for k in keys}
            for k,q in block.items():
                assert q['thinking_enabled'] and hashlib.sha256(q['response'].encode()).hexdigest()==q['response_sha256']
                assert all(q[f]==base[k][f] for f in ('problem_id','prompt_sha256','reference_code','sample_id'))
            jobs.append(grading.submit(se.batch,s,root,'train',block,f'chunk{pos:03d}'))
            pos+=40
        samples=validate(future.result())
        for job in jobs:data.update(job.result())
    return samples,data

def collect(s):
    dest=working(s)
    root=ROOT/f'step{s}/kb'
    root.mkdir(parents=True,exist_ok=True)
    source=root/'turn1_generations.jsonl'
    original=OLD7000/'turn1_generations.jsonl'
    if s==7000 and original.exists() and not source.exists():
        shutil.copyfile(original,source)
    assert kb.SETTINGS['gpu_memory_utilization']==.1 and measure.GPU==GPU
    streamed={}
    if s!=7000 or not source.exists() or len(kb.records(source))!=800:
        if s==7000 and not (root.parent/'model').exists() and (OLD7000.parent/'model/export_verified.json').is_file():
            (root.parent/'model').symlink_to(OLD7000.parent/'model',target_is_directory=True)
        model=measure.export(s)
        assert readj(model/'export_verified.json')['source']['actor_sha256']==readj(C/f'bn_verified/{s}.json')['sha256'][MODEL]
        kb.launch_gpu=gated
        if s!=7000:
            samples,streamed=stream(s,root)
        else:kb.generate(s,root)
    if s==7000:samples=validate(kb.records(source))
    grades={}
    for mode,items in samples.items():
        data=existing(OLD7000,mode,items) if s==7000 else (streamed if mode=='train' else {})
        remaining=sorted(items.keys()-data.keys())
        def chunk(i):
            part={k:items[k] for k in remaining[i::2]}
            return se.batch(s,root,mode,part,'wr2part'+str(i))
        with ThreadPoolExecutor(2) as pool:
            for block in pool.map(chunk,[0,1]):
                assert not data.keys()&block.keys()
                data.update(block)
        assert data.keys()==items.keys()
        se.check_pairs(items,data)
        grades[mode]=data
    return samples,grades

def oom(x):
    e=x['evaluation']
    return se.issue(e)=='oom' or str(e.get('error_code','')).upper() in ('CUDA_OOM','OUT_OF_MEMORY','OOM_ERROR')

def result(scores,bad):
    maps={}
    for mode,rows in scores.items():
        maps[mode]={(x['problem'],x['sample']):x for x in rows if (mode,x['problem'],x['sample']) not in bad}
    a,b=maps['train'],maps['eval']
    bn=lambda d:{k for k,x in d.items() if k[0] in kb.BN and x['strict']}
    ta,tb=bn(a),bn(b)
    counts=Counter(k[0] for k in ta&tb)
    other=[x for k,x in a.items() if k[0] not in kb.BN]
    return dict(train=len(ta),eval=len(tb),both=len(ta&tb),solved=sorted(k for k,v in counts.items() if v>=4),
        non_bn=sum(x['clean'] for x in other),non_bn_n=len(other),train_n=sum(k[0] in kb.BN for k in a),
        eval_n=len(b),paired_n=len(a.keys()&b.keys()),oom_missing=len(bad),
        strict=sum(x['strict'] for x in a.values()),clean=sum(x['clean'] for x in a.values()),
        other_unresolved=sum(x['unresolved'] for x in list(a.values())+list(b.values())))

def finish(s,samples,grades,dest,run=True):
    def snapshot(name):
        bad={(mode,v['problem_id'],v['sample_id']) for mode,d in grades.items() for v in d.values() if oom(v) or se.issue(v['evaluation'])=='timeout'}
        rows={mode:kb.score(items,grades[mode],dest/f'{mode}_{name}.jsonl') for mode,items in samples.items()}
        for mode,vals in rows.items():
            for x in vals:
                if (mode,x['problem'],x['sample']) in bad:
                    x.update(raw=None,clean=None,strict=None,unresolved=True,oom=True)
            kb.write_records(dest/f'{mode}_{name}.jsonl',vals)
        return result(rows,bad)
    before=snapshot('before')
    pending=[(mode,k) for mode,d in grades.items() for k,x in d.items() if oom(x)]
    def info(mode,k):
        x=grades[mode][k]
        return dict(mode=mode,key=k,problem=x['problem_id'],sample=x['sample_id'],sha=x['response_sha256'])
    tasks=[info(m,k) for m,k in pending]
    atomic(dest/'oom.json',tasks)
    if not run:return before
    changes=[]
    for mode,k in pending:
        while free()[0]<20480:time.sleep(10)
        label='timeout_serial' if se.issue(grades[mode][k]['evaluation'])=='timeout' else f'wr2oom_{k[0]}_{k[1]}'
        if label=='timeout_serial':label+=f'_{k[0]}_{k[1]}'
        new=se.batch(s,dest,mode,{k:samples[mode][k]},label)[k]
        assert new['response_sha256']==grades[mode][k]['response_sha256']
        grades[mode][k]=new
        changes.append(dict(**info(mode,k),still_oom=oom(new),issue=se.issue(new['evaluation'])))
        atomic(dest/'oom_results.json',changes)
    after=snapshot('after')
    doc=dict(step=s,before=before,after=after,regraded=len(changes),changes=changes)
    atomic(dest/'joined.json',doc)
    atomic(dest/'grading_done.json',dict(step=s,joined=sha(dest/'joined.json'),time=time.time()))
    print(time.ctime(),doc,flush=True)
    return doc

def board():
    lines=['# WR2 GPU1','[KNOWN] BN strict train/eval/both; solved >=4/8 both. Other clean. OOM unresolved excluded; nominal totals 88/88/88 and 712.']
    for s in range(7050,10001,50):
        loc=working(s)
        if (loc/'grading_done.json').exists():
            doc=readj(loc/'joined.json')
            a=doc['after']
            lines.append(f"[COMPUTED] {s}: BN {a['train']}/{a['train_n']} | {a['eval']}/{a['eval_n']} | {a['both']}/{a['paired_n']}; solved {a['solved']}; non-BN {a['non_bn']}/{a['non_bn_n']}; OOM regraded {doc['regraded']}, remaining {a['oom_missing']}.")
        elif (loc/'attention.json').exists():lines.append(f'[KNOWN] {s}: needs attention')
    atomic(HERE/'bn_progress.md','\n\n'.join(lines)+'\n')

def one(s):
    loc=working(s)
    loc.mkdir(exist_ok=True)
    if (loc/'grading_done.json').exists():return
    if s==7000:
        while not (OLD7000/'serial.json').exists() or not (R/'measure/ladder_open/7000/joined.json').exists():
            if (D/'panel7000_failure.txt').exists():break
            time.sleep(5)
    for i in range(1,4):
        stamp=loc/f'attempt{i}.json'
        if stamp.exists():continue
        atomic(stamp,dict(time=time.ctime()))
        try:
            sealed()
            rec=readj(C/f'bn_verified/{s}.json')
            assert rec['full_hash']=='complete' and int((M/stepname(s)/'.archive_complete').read_text())==s
            samples,grades=collect(s)
            finish(s,samples,grades,loc)
            return
        except Exception:
            atomic(loc/f'error{i}.txt',traceback.format_exc())
            traceback.print_exc()
            if i<3:time.sleep(30)
    atomic(loc/'attention.json',dict(step=s,time=time.ctime()))
if __name__=='__main__':
    with exclusive(HERE/'evaluation.lock'):
        ROOT.mkdir(exist_ok=True)
        measure.RESULTS=kb.RESULTS=ROOT
        for step in range(7050,10001,50):
            while not (M/stepname(step)/'.archive_complete').is_file():time.sleep(15)
            one(step)
            board()

