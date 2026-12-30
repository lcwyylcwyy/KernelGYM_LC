"""Same 6500 protocol. Publish first results and replace only OOM/timeouts after both passes."""
from paths import *
import re, fcntl
from collections import Counter
import progress
sys.path.insert(0,str(OLD))
import measure, bench as kb
sys.path.pop(0)
measure.RUN=kb.RUN=R
measure.RESULTS=kb.RESULTS=R/'measure'
def issue(e):
    # Raw numerics can pass while the causal check OOMs. Count that answer once.
    m=e.get('metadata') or {}
    msg=' '.join(str(x or '') for x in (e.get('error_code'),e.get('error_message'),m.get('runtime_error'),m.get('runtime_error_name'),
        m.get('triton_audit_error'),m.get('triton_causal_check'),m.get('correctness_report'),m.get('triton_semantic_coverage')))
    if re.search(r'out[ _]?of[ _]?memory|CUBLAS_STATUS_ALLOC_FAILED|CUDA_ERROR_OUT_OF_MEMORY|\bOOM\b',msg,re.I):
        return 'oom'
    if e.get('status')=='timeout' or re.search(r'TIMEOUT_ERROR|timed out|timeout exceeded',msg,re.I):
        return 'timeout'
def check_pairs(rows,grades):
    for k,g in grades.items():
        assert g['problem_id']==rows[k]['problem_id'] and g['response_sha256']==rows[k]['response_sha256']
def batch(s,root,phase,rows,label):
    if not rows:return {}
    plan=kb.SETTINGS['profiler_plan']
    assert plan['server']=='http://127.0.0.1:18277'
    loc=root/phase/label
    loc.mkdir(parents=True,exist_ok=True)
    src=loc/'generations.jsonl'
    dest=loc/'evaluations.jsonl'
    if src.exists():assert kb.records(src)==rows
    else:kb.write_records(src,rows.values())
    grades=kb.records(dest) if dest.exists() else {}
    check_pairs(rows,grades)
    if set(grades)!=set(rows):
        seconds=300 if label.startswith('timeout_serial') else 150
        n=2 if label=='first' else 1
        print(time.ctime(),s,phase,label,'remaining',len(rows)-len(grades),n,seconds,flush=True)
        measure.call([plan['python'],'-B',kb.HARNESS/'profile_turn1_offline.py','--generations',src,
            '--evaluations',dest,'--output-dir',loc/'artifacts','--server-url',plan['server'],
            '--task-prefix',f'r3bn_{s}_{phase}_{label}','--expected',len(rows),'--concurrency',n,
            '--num-correct-trials',5,'--num-perf-trials',1,'--task-timeout',seconds,'--client-timeout',1200,
            '--max-retries',120,'--extraction-mode','protocol','--reference-backend','torch_compile',
            '--correctness-only','--detect-decoy','--force-refresh'],loc/'grade.log')
        grades=kb.records(dest)
    assert set(grades)==set(rows)
    check_pairs(rows,grades)
    return grades
def summarize(s,root,samples,grades):
    scored={}
    for mode,questions in samples.items():
        path=root/(mode+'_scored.jsonl')
        scored[mode]=kb.score(questions,grades[mode],path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)
    a=[r for r in scored['train'] if r['problem'] in kb.BN]
    b=scored['eval']
    o=[r for r in scored['train'] if r['problem'] not in kb.BN]
    assert (len(a),len(b),len(o))==(88,88,712)
    data=dict(step=s,bn_train=kb.sums(a),other=kb.sums(o))
    atomic(root/'train_scores.json',data)
    data.update(bn_eval=kb.sums(b),per_problem={i:{mode:kb.sums([r for r in rr if r['problem']==i]) for mode,rr in [('train',a),('eval',b)]} for i in sorted(kb.BN)})
    atomic(root/'scores.json',data)
    return scored
def grade(s):
    root=kb.RESULTS/f'step{s}/kb'
    root.mkdir(parents=True,exist_ok=True)
    orig=root/'before_serial'
    orig.mkdir(exist_ok=True)
    train=kb.generate(s,root)
    base=kb.records(kb.BASE/'step6500/turn1_generations.jsonl')
    assert train.keys()==base.keys() and len(train)==800
    for k,q in train.items():
        assert q['thinking_enabled'] and q['response_sha256']==hashlib.sha256(q['response'].encode()).hexdigest()
        assert all(q[x]==base[k][x] for x in ['prompt_sha256','reference_code','problem_id','sample_id'])
    ev={k:kb.eval_copy(q) for k,q in train.items() if q['problem_id'] in kb.BN}
    assert len(ev)==88
    if (root/'eval_mode.jsonl').exists():assert kb.records(root/'eval_mode.jsonl')==ev
    else:kb.write_records(root/'eval_mode.jsonl',ev.values())
    samples=dict(train=train,eval=ev)
    grades={p:batch(s,root,p,r,'first') for p,r in samples.items()}
    before=summarize(s,orig,samples,grades)
    def joint(z):
        return len(set.intersection(*[{(r['problem'],r['sample']) for r in rows if r['strict']} for rows in z.values()]))
    changes=[]
    for kind in ('oom','timeout'):
        for p,r in samples.items():
            assert not (root/p/'timeout_retry/evaluations.jsonl').exists()
            todo={k:q for k,q in r.items() if issue(grades[p][k]['evaluation'])==kind and
                  not any(i['phase']==p and i['key']==k for i in changes)}
            print(time.ctime(),s,kind,p,len(todo),flush=True)
            for k,g in batch(s,root,p,todo,kind+'_serial').items():
                assert g['response_sha256']==grades[p][k]['response_sha256']
                changes.append(dict(kind=kind,phase=p,key=k,problem=g['problem_id'],sample=k[1],
                    before_raw=grades[p][k]['evaluation'].get('correctness'),before_code=grades[p][k]['evaluation'].get('error_code'),
                    after=issue(g['evaluation']),code=g['evaluation'].get('error_code')))
                grades[p][k]=g
    after=summarize(s,root,samples,grades)
    for x in changes:
        def row(d):
            return next(r for r in d[x['phase']] if (r['problem'],r['sample'])==(x['problem'],x['sample']))
        assert row(before)['sha']==row(after)['sha']
        x.update({k:row(after)[k] for k in ['strict','clean','raw','unresolved']})
    counts={}
    for kind in ('oom','timeout'):
        group=[x for x in changes if x['kind']==kind]
        counts[kind]=dict(before=len(group),after=sum(issue(x['evaluation'])==kind for data in grades.values() for x in data.values()),
            changed=sum(x['after']!=kind for x in group),clean=sum(x['clean'] for x in group),strict=sum(x['strict'] for x in group))
    progress.save_step(s)
    assert progress.metrics(s)['bn']['strict'][2]==joint(after)
    atomic(root/'serial.json',dict(step=s,counts=counts,both=[joint(before),joint(after)],changes=changes,finished=time.time()))
    print('merged',s,counts,progress.metrics(s)['bn']['strict'],progress.metrics(s)['other'],flush=True)
if __name__=='__main__':
    s=int(sys.argv[1])
    assert s%50==0 and s>=6800 and latest()==s
    with (D/'serial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if 'check' in sys.argv:
            r=kb.RESULTS/'step6800/kb'
            x=kb.records(r/'turn1_generations.jsonl')
            assert kb.records(r/'train/first/generations.jsonl')==x
            v=kb.records(r/'train/first/evaluations.jsonl')
            check_pairs(x,v)
            print(len(x),Counter(issue(g['evaluation']) for g in v.values()))
            assert len([kb.eval_copy(g) for g in x.values() if g['problem_id'] in kb.BN])==88
        else:grade(s)

