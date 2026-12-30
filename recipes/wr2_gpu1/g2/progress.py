"""Join by problem and sample, then verify both response hashes. Never pool spatial and 2D."""
from paths import *
from collections import defaultdict,Counter
import fcntl
P=R/'measure'
out=P/'ladder_open'
ids={11,15,33,39,41,52,72,73,77,84,97}
def keyed(p,*fields):
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    lookup={tuple(r[k] for k in fields):r for r in rows}
    assert len(lookup)==len(rows)
    return lookup
def metrics(step):
    place=P/f'step{step}/kb'
    a=keyed(place/'train_scored.jsonl','problem','sample')
    b=keyed(place/'eval_scored.jsonl','problem','sample')
    v=keyed(place/'eval_mode.jsonl','problem_id','sample_id')
    assert b.keys()==v.keys()=={(i,j) for i in ids for j in range(8)} and set(b)<=set(a)
    for key,x in v.items():
        assert a[key]['sha']==x['original_response_sha256']
        assert b[key]['sha']==x['response_sha256']==hashlib.sha256(x['response'].encode()).hexdigest()
    if step>=6800 or step%100==0 or step==6550:
        assert set(a)=={(i,j) for i in range(1,101) for j in range(8)}
    else:assert a.keys()==b.keys()
    def counts(keys):
        groups={}
        for name in ('clean','strict','raw'):
            groups[name]=[sum(bool(src[k][name]) for k in keys) for src in (a,b)]
            together=[k for k in keys if a[k][name] and b[k][name]]
            groups[name].append(len(together))
            groups[name+'_both_ids']=len({p for p,j in together})
        groups['unresolved']=[sum(bool(src[k]['unresolved']) for k in keys) for src in (a,b)]
        return groups
    other=[r for k,r in a.items() if k not in b]
    return dict(step=step,bn=counts(b.keys()),per={i:counts([k for k in b if k[0]==i]) for i in sorted(ids)},
                other=sum(r['clean'] for r in other) if other else None,other_missing=sum(r['unresolved'] for r in other))
def lanes(cells):
    ans={}
    for label,sel in [('2D',lambda r:r==2),('spatial',lambda r:r>=3)]:
        part=[x for x in cells if sel(x['rank'])]
        assert len(part)==(16 if label=='2D' else 31)
        def count(items):return [sum(r[k] for r in items) for k in ['strict','n','missing']]
        ans[label]={'all':count(part)}
        for tag in sorted({x['rung'] for x in part}):
            ans[label][tag]=count([x for x in part if x['rung']==tag])
    return ans
def save_step(step,panel=False):
    folder=out/str(step)
    folder.mkdir(exist_ok=True,parents=True)
    data=metrics(step)
    if step==6500:assert data['other']==522 and data['bn']['strict'][1]==53
    if panel:
        z=readj(folder/'panel.json')
        assert z['step']==step and z['sha']==readj(P/f'step{step}/model/export_verified.json')['model_sha256']
        data['held']=lanes(z['groups'])
    data['solved4']=sorted(int(i) for i,v in data['per'].items() if v['strict'][2]>=4)
    retry=P/f'step{step}/kb/serial.json'
    if retry.exists():data['retry']=readj(retry)['counts']
    atomic(folder/'joined.json',data)
def trace():
    f=R/'ladder21_events.jsonl'
    rows=[json.loads(l) for l in f.read_bytes().splitlines() if l.endswith(b'}')]
    rows=rows[max(i for i,x in enumerate(rows) if x['event']=='migration'):]
    step=int((C/'bn_verified/LATEST').read_text())
    return step,[x for x in rows if x['step']<=step]
def describe(step,events):
    opened={t:events[0]['step'] for t in events[0]['opened']}
    hist=defaultdict(list)
    reviews=proposals=0
    for x in events:
        if x['event']=='unlock':opened[x['tag']]=x['step']
        if x['event']=='observed' and not x['masked']:hist[x['tag']].append((x['step'],x['n']))
        if x['event']=='proposal':proposals+=1;reviews+=int(x['selection']=='review')
    zero=[]
    for t,when in opened.items():
        valid=[n for s,n in hist[t] if s>=when]
        if len(valid)>=5 and not any(valid[-5:]):zero.append(t)
    body=[f'[KNOWN] 已验证 Step {step}。复习提议 {reviews}/{proposals}。已解锁：'+', '.join(sorted(opened))+'。']
    if zero:body.append('[COMPUTED] 连续五组零通过，需探测过渡题：'+', '.join(zero))
    return body
def alerts(entries):
    warnings=[]
    for x in entries:
        if x['bn']['strict'][1]<53:
            warnings.append(f"[COMPUTED] Step {x['step']}：BN eval 严格正确 {x['bn']['strict'][1]}/88，低于 53/88。")
        if x['other'] is not None and x['other']<500:
            warnings.append(f"[COMPUTED] Step {x['step']}：非 BN clean {x['other']}/712，低于 500/712。")
    return warnings
def render():
    out.mkdir(exist_ok=True)
    with (out/'progress.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        step,events=trace()
        cfg=readj(D/'policy.json')
        pending=readj(R/'continuation.json') if (R/'continuation.json').exists() else {}
        entries=sorted((readj(p) for p in out.glob('*/joined.json')),key=lambda x:x['step'])
        lines=['# BN 专项进度','']+alerts(entries)
        if (out/'ssd_moves.md').exists() and not (out/'plateau.md').exists():
            lines.append((out/'ssd_moves.md').read_text().strip())
        if pending.get('status')=='needs inspection':lines.append('[KNOWN] 交接需要检查：见 continuation.json。')
        for flag in ['plateau.md','evaluation_issue.md']:
            if (out/flag).exists() and (out/flag).read_text().strip():lines.append((out/flag).read_text())
        lines+=describe(step,events)
        lines+=[f"[KNOWN] {time.ctime()}，本段目标 {cfg['target']}；{pending.get('status','准备中')}。自 6800 起每 50 步评 BN 和非 BN，下一段训练等待评估结束。",
            '[KNOWN] 同一条生成分别测 train 和 eval，双过要求同一条同时通过。严格正确 = clean 且 op 与 byte 均 ≥95%。未决保留分母。历史原始全测保留非 BN；空白表示未测，不是零。',
            '', '|Step|T2 严格 2D · 3D+|L1 严格 2D · 3D+|留出 2D · 3D+|BN 严格 train/88|eval/88|双过/88|至少1答双过/11|≥4/8 双过题/11|BN clean 训 · 推 · 双|未决 训 · 推 · 留出|非 BN clean/712 (差)|OOM 前→后|超时 前→后|',
            '|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|']
        for x in entries:
            def rate(tag):
                if 'held' not in x:return '-'
                return ' · '.join('%d/%d'%tuple(y[tag][:2]) for y in x['held'].values())
            h=x.get('held')
            missing=sum(v['all'][2] for v in h.values()) if h else '-'
            n=x['other'];other='-' if n is None else f"{n} ({n-522:+d}, 未决 {x['other_missing']})"
            b=x['bn']
            cols=[x['step'],rate('T2'),rate('1'),rate('all'),*b['strict'],b['strict_both_ids'],sum(v['strict'][2]>=4 for v in x['per'].values()),
                  ' · '.join(map(str,b['clean'])),' · '.join(map(str,[*b['unresolved'],missing])),other]
            for kind in ('oom','timeout'):
                record=x.get('retry',{}).get(kind)
                cols.append(f"{record['before']}→{record['after']}" if record else '-')
            lines.append('| '+' | '.join(map(str,cols))+' |')
        lines+=['','[KNOWN] 唯一固定留出面板 47 组，每组 16 条；2D 16 组，3D/4D/5D 合计 31 组。逐组结果见 measure/ladder_open/<step>/panel.json；逐题双模式见 joined.json。']
        atomic(R/'bn_progress.md','\n'.join(lines)+'\n')
if __name__=='__main__':
    if sys.argv[1:] == ['init']:
        for s in (6500,6550):save_step(s)
        assert len(alerts([{'step':1,'bn':{'strict':[0,52,0]},'other':499}]))==2
    render()
