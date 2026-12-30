"""Read the old branch only. Supplement timeouts after evaluation; never signal training."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/'wr2_segments'))
from eval_loop import *
def make(s):
    loc=working(s)
    assert readj(loc/'grading_done.json')['joined']==sha(loc/'joined.json')
    d=O/f'analysis{s}'
    d.mkdir(exist_ok=True)
    samples=validate(kb.records(ROOT/f'step{s}/kb/turn1_generations.jsonl'))
    doc=readj(loc/'joined.json')
    codes={}
    counts={}
    for mode,items in samples.items():
        entries={(v['problem'],v['sample']):v for v in map(json.loads,(loc/f'{mode}_after.jsonl').open())}
        raw={}
        roots=[ROOT/f'step{s}/kb'] if s==7050 else [OLD7000]
        for home in roots+[loc]:
            for f in sorted((home/mode).glob('*/evaluations.jsonl')):
                batch=kb.records(f)
                se.check_pairs(items,batch)
                raw.update(batch)
        assert set(raw)==set(items)
        retry={}
        for k,a in raw.items():
            q=items[k]
            key=q['problem_id'],q['sample_id']
            if mode=='train' and key[0] in kb.BN:codes[key]=a['kernel_extraction']['kernel_code'] or ''
            assert entries[key]['sha']==q['response_sha256']
            if s==7050 and se.issue(a['evaluation'])=='timeout' and not any(x['mode']==mode and tuple(x['key'])==k for x in doc['changes']):retry[k]=q
        if retry:
            while free()[0]<20480:time.sleep(15)
            ans=se.batch(s,d,mode,retry,'timeout_serial')
            for a in kb.score(retry,ans,d/f'{mode}_supplement.jsonl'):
                entries[a['problem'],a['sample']]=a
        counts[mode]=entries
    assert len(codes)==88
    table=[]
    for i in sorted(kb.BN):
        keys=[(i,j) for j in range(8)]
        a,b=[{k for k in keys if counts[m][k]['strict']} for m in ('train','eval')]
        table.append([i,len(a),len(b),len(a&b),sum('.training' not in codes[k] for k in keys),sum(any(counts[m][k]['unresolved'] for m in counts) for k in keys)])
    totals=[sum(t[j] for t in table) for j in range(1,6)]
    print(s,totals,flush=True)
    if s==7000:assert totals[:4]==[47,55,37,20]
    atomic(d/'summary.json',dict(step=s,rows=table,totals=totals))
    text=f'# Step {s} BN\n\n[COMPUTED] 每题 8 条；未决不算通过。缺切换按提取代码中没有 .training 统计。\n\n|题|Train|Eval|双对|缺切换|未决对|\n|---|---:|---:|---:|---:|---:|\n'
    atomic(D.parent/'small_probe'/f'from_codex_wr2_bn_{s}_scores_20261226.md',text+''.join('|'+ '|'.join(map(str,row))+'|\n' for row in table+[['合计',*totals]]))
with exclusive(O/'score7050.lock'):
    make(7000)
    if 'watch' in sys.argv:
        while not (working(7050)/'grading_done.json').is_file():time.sleep(20)
        make(7050)
