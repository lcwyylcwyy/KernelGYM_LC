"""Read-only reporting from paired generation and final retry records."""
from eval_loop import *
from observe_wr2 import record_window,Tokenizer
import re
oldops=D.parent/'wr2_segments'
legacy=R.with_name('wr2_after6950')
categories=[
 ('超时',r'timed? ?out'),('OOM',r'out of memory|cuda_oom'),
 ('非法访存',r'illegal (?:memory )?access|misaligned address|device-side assert'),
 ('numel 超上限',r'numel|too many elements|maximum number of elements|131072|tensor is too large'),
 ('维度/拆包',r'unpack|too many indices|broadcast|dimension|shape|size mismatch|rank mismatch|out of range|size of tensor'),
 ('漏传参数',r'missing .*argument|required positional|must be supplied|not enough arguments'),
 ('张量当标量',r'converted to (?:a |an )?(?:python )?(?:scalar|index)|only one element|boolean value of tensor|expected .*int.*tensor|cannot interpret .*tensor|tensor.*cannot be interpreted|must be .*not tensor')]
def error(e):
    if se.issue(e)=='timeout':return '超时'
    if se.issue(e)=='oom':return 'OOM'
    msg=str(e.get('error_message'))+' '+str((e.get('metadata') or {}).get('runtime_error'))
    for name,pat in categories:
        if re.search(pat,msg,re.I):return name
    return '其他编译错误' if not e.get('compiled') or re.search('CompilationError|compile|ptxas',msg,re.I) else '其他运行错误'
def score(s,ops,old=False):
    loc=ops/f'eval{s}'
    assert readj(loc/'grading_done.json')['joined']==sha(loc/'joined.json')
    folder=ops/f'measure/step{s}/kb'
    items=validate(kb.records(folder/'turn1_generations.jsonl'))['train']
    gn={k for k,q in items.items() if 'GroupNorm' in q['reference_code']}
    assert len(gn)==128 and len({items[k]['problem_id'] for k in gn})==16
    src=legacy/'measure/step7000/kb' if old else folder
    data=existing(src,'train',items) if old else {}
    for home in ([loc] if old else [src,loc]):
        for f in sorted((home/'train').glob('*/evaluations.jsonl')):
            rows=kb.records(f)
            se.check_pairs(items,rows)
            data.update(rows)
    assert set(data)==set(items)
    final={(x['problem'],x['sample']):x for x in map(json.loads,(loc/'train_after.jsonl').open())}
    assert len(final)==800
    counts=Counter(dict.fromkeys(['compiled','runnable','clean','strict','unresolved','gn_clean','gn_strict','gn_not_run','gn_unresolved'],0))
    errors=Counter(dict.fromkeys([n for n,_ in categories]+['其他编译错误','其他运行错误'],0))
    for k,q in items.items():
        row=final[q['problem_id'],q['sample_id']]
        assert row['sha']==q['response_sha256']==data[k]['response_sha256']
        e=data[k]['evaluation']
        c=bool(e.get('compiled'))
        ok=c and not (e.get('metadata') or {}).get('runtime_error') and str(e.get('error_code')).upper()!='RUNTIME_ERROR'
        if se.issue(e) in ('oom','timeout'):ok=False
        if not ok:errors[error(e)]+=1
        counts.update(dict(compiled=int(c),runnable=int(ok),clean=int(bool(row['clean'])),
                           strict=int(bool(row['strict'])),unresolved=int(bool(row['unresolved']))))
        if k in gn:
            counts.update(dict(gn_clean=int(bool(row['clean'])),gn_strict=int(bool(row['strict'])),gn_not_run=int(not ok),gn_unresolved=int(bool(row['unresolved']))))
    a=readj(loc/'joined.json')['after']
    assert counts['clean']==a['clean'] and counts['runnable']+sum(errors.values())==800
    doc=dict(step=s,branch=str(ops),n=800,gn_n=128,bn_n=88,counts=counts,not_run=errors,bn={x:a[x] for x in ['train','eval','both','paired_n']})
    atomic(HERE/f'slot_metrics_{s}.json',doc)
    print(doc,flush=True)
    return doc
def ten(start):
    def ts(root,s):return readj(root/f'checkpoints/bn_verified/{s}.json')['ts']
    trials=[]
    with (R/'staged_collection.jsonl').open() as f:
        for line in f:
            if not line.endswith('\n'):break
            x=json.loads(line)
            if x.get('runnable_practice') and x['event']=='inspected' and start<x['policy_step']<=start+10:
                trials.append(dict(step=x['policy_step'],uid=x['dataset_key'][0],lane=x['stats']['runnable_lane'],
                                   failed=x['stats']['runnable_failures'],unknown=x['stats']['runnable_unknown'],accepted=x['accepted']))
    prior=(ts(legacy,start)-ts(legacy,start-10))/10
    # First save interval includes launcher time; steady average excludes it.
    recent=(ts(R,start+10)-ts(R,start+1))/9
    elapsed=(ts(R,start+10)-readj(HERE/'activated.json')['time'])/10
    doc=dict(start=start,attempts=len(trials),admitted=sum(int(x['accepted']) for x in trials),groups=trials,
             previous10_s=prior,post10_including_launch_s=elapsed,steady9_s=recent,change_pct=100*(recent/prior-1))
    atomic(HERE/'runnable_first10.json',doc)
    print(doc,flush=True)
def watch_reports():
    start=readj(HERE/'activated.json')['start']
    ops=oldops if LINEAGE=='A' else HERE
    pending=set(range((start//50+1)*50,10001,50))
    window=(start//5+1)*5
    tok=None
    while pending or not (HERE/'runnable_first10.json').exists():
        if (HERE/'fallback.json').exists():return
        if (HERE/'first_verified.json').exists():
            if verified()>=start+10 and not (HERE/'runnable_first10.json').exists():
                ten(start)
            for step in sorted(pending):
                if (ops/f'eval{step}/grading_done.json').is_file():
                    try:score(step,ops)
                    except Exception:atomic(HERE/f'report_error_{step}.txt',traceback.format_exc())
                    else:pending.remove(step)
            if LINEAGE=='A' and verified()>=window:
                p=R/f'constants/{window}.json'
                if p.exists() or (ops/f'constant_error_{window}.txt').exists():
                    if not p.exists() or readj(p)['missing']:
                        try:
                            if not tok:tok=Tokenizer.from_file(str(Path(config()['actor_rollout_ref']['model']['path'])/'tokenizer.json'))
                            record_window(window,tok)
                        except Exception:atomic(HERE/f'constant_error_{window}.txt',traceback.format_exc())
                    window+=5
        time.sleep(15)
if __name__=='__main__':
    if sys.argv[1:]==['test']:
        assert score(7000,oldops,True)['bn']['both']==37
    else:
        assert sys.argv[1:]==['watch']
        with exclusive(HERE/'slot_report.lock'):watch_reports()

