"""Freeze the comparison before any pause. CPU-only for preparation and scoring."""
import hashlib,json,sys,ast,os
from collections import Counter
from pathlib import Path as P
D=P(__file__).resolve().parent
BN=D.parents[1]
M=BN/'wr2_segments/measure/step7600/kb'
A=BN/'wr2_segments/eval7600'
sys.path[:0]=[str(BN/'small_train'),str(BN/'small_train/drkernel'),'/home/lingc1/NVS/KernelGYM_LC']
import bench as kb
from typing import Any
harness=kb.HARNESS/'profile_turn1_offline.py'
tree=ast.parse(harness.read_text())
func,=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='runtime_failed']
exec(compile(ast.Module(body=[func],type_ignores=[]),str(harness),'exec'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def k(q):return q['dataset_index'],q['sample_id']
def project(s,a):
    e=a['evaluation']
    assert a['response_sha256']==s['sha'] and a['problem_id']==s['problem'] and a['sample_id']==s['sample']
    return dict(correct=s['raw'],strict=s['strict'],clean=s['clean'],compiled=bool(e['compiled']),
                runnable=bool(e['compiled']) and not runtime_failed(e),unresolved=s['unresolved'])
def load():
    qs=kb.records(M/'turn1_generations.jsonl')
    assert len(qs)==800
    v={}
    for mode in ('train','eval'):
        grades={}
        for p in sorted((M/mode).glob('*/evaluations.jsonl')):
            part=kb.records(p)
            assert not grades.keys()&part.keys()
            grades.update(part)
        for p in sorted((A/mode).glob('wr2oom_*/evaluations.jsonl')):
            grades.update(kb.records(p))
        scores=[json.loads(x) for x in (A/(mode+'_after.jsonl')).read_text().splitlines()]
        assert len(grades)==len(scores)==(800 if mode=='train' else 88)
        idx={(r['problem'],r['sample']):r for r in scores}
        for key,a in grades.items():
            q=qs[key] if mode=='train' else kb.eval_copy(qs[key])
            s=idx[q['problem_id'],q['sample_id']]
            assert q['response_sha256']==digest(q['response'])==s['sha']
            v[key,mode]=q,a,s,project(s,a)
    return qs,v
def category(exp):
    if not exp['compiled']:return 'compile_fail'
    if not exp['runnable']:return 'runtime_fail'
    if not exp['correct']:return 'wrong'
    return 'strict' if exp['strict'] else 'raw_only'
def freeze(out):
    qs,v=load()
    by={}
    for key,q in qs.items():
        modes=['train','eval'] if q['problem_id'] in kb.BN else ['train']
        if any(v[key,m][-1]['unresolved'] for m in modes):continue
        by.setdefault(q['problem_id'],[]).append(key)
    # Always include the only non-timeout compiler failure; match the other
    # categories round-robin by problem. Stable ordering independent of log order.
    assert set(by)==set(range(1,101)),set(range(1,101))-set(by)
    ids=[]
    for pid in sorted(by):
        def rank(key):
            e=v[key,'train'][-1]
            desired=['strict','runtime_fail','wrong','strict'][pid%4]
            return (e['compiled'],category(e)!=desired,qs[key]['response_sha256'])
        ids.append(min(by[pid],key=rank))
    return make(ids,v,out)
def make(ids,v,out):
    rows=[]
    for key in ids:
        tr=v[key,'train'][0]
        for mode in (['train','eval'] if tr['problem_id'] in kb.BN else ['train']):
            q,a,s,exp=v[key,mode]
            rows.append(dict(problem=q['problem_id'],name=q['problem_name'],sample=q['sample_id'],
                       dataset_index=key[0],mode=mode,response_sha256=s['sha'],reference_sha256=digest(q['reference_code']),
                       expected=exp,kind=category(exp),original_error=a['evaluation'].get('error_code')))
    assert len(rows)==111 and len({r['problem'] for r in rows})==100
    assert {'strict','wrong','compile_fail','runtime_fail'}<={r['kind'] for r in rows}
    data=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
    return rows,data
def check_scores(questions,grades,expected,out):
    assert set(questions)==set(grades)==set(expected)
    rows=kb.score(questions,grades,out)
    assert len(rows)==len(questions)
    wrong={}
    for s,key in zip(rows,questions):
        actual=project(s,grades[key])
        e=expected[key]
        assert s['sha']==e['response_sha256']==questions[key]['response_sha256']
        assert digest(questions[key]['reference_code'])==e['reference_sha256']
        if actual!=e['expected']:wrong[key]=actual
    return wrong
if __name__=='__main__':
    dest=D/'check100.jsonl'
    rows,data=freeze(dest)
    if dest.exists():assert data==dest.read_text()
    else:
        with dest.open('x') as f:f.write(data)
    print('check100',sha(dest),'harness',sha(harness))
    qs,v=load()
    for mode in ('train','eval'):
        exp={(r['dataset_index'],r['sample']):r for r in rows if r['mode']==mode}
        results={key:v[key,mode][1] for key in exp}
        questions={key:v[key,mode][0] for key in exp}
        diff=check_scores(questions,results,exp,D/f'offline_{mode}_{os.getpid()}.jsonl')
        print(mode,len(exp),Counter(r['kind'] for r in exp.values()),'mismatches',len(diff),list(diff)[:4])
        assert not diff
