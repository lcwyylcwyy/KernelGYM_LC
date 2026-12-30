"""WR2 post-save measurements. No trainer locks, stop files or controller writes."""
from paths import *
import fcntl,traceback,ast,re
from collections import Counter
from kernel.wr2_bn_measure import bank
from constant_read import flags,constant_flags,extract_kernel_code
from tokenizers import Tokenizer
def classify(text,meta):
    values=flags(text,meta)
    if meta["eps"] is None:
        for k in ("eps","train_eps","eval_eps"):values[k]=None
    if meta["momentum"] is None:values["momentum"]=None
    values["train_momentum"]=values["momentum"]
    values["eval_momentum"]=None
    # Evaluate the old update detector on the opposite mode as well. An observed
    # running update in eval is a warning, never a pass, even with the right value.
    try:
        tree=ast.parse(extract_kernel_code(text) or '')
        for node in ast.walk(tree):
            if isinstance(node,ast.If) and re.fullmatch(r'(not )?self(\.\w+)?\.training',ast.unparse(node.test)):
                node.body,node.orelse=node.orelse or [ast.Pass()],node.body
        values["eval_momentum"]=constant_flags(ast.unparse(tree),meta)["momentum"]
    except Exception:pass
    values['eval_update_detected']=values["eval_momentum"] is not None
    return values
def counts(rows):
    result=dict(n=len(rows),cut=sum(r["cut"] for r in rows),
        eval_update_detected=sum(x['eval_update_detected'] for x in rows))
    for field in ('eps','train_eps','eval_eps','momentum','train_momentum','eval_momentum','unbiased'):
        c=Counter(x[field] for x in rows)
        result[field]=dict(right=c[True],wrong=c[False],unknown=c[None])
    return result
def record_window(s,tok,base=R,targets=None):
    targets=bank() if targets is None else targets
    output=base/'constants'
    output.mkdir(exist_ok=True)
    groups={}
    with (base/'staged_collection.jsonl').open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):break
            x=json.loads(line)
            if x['event']=='inspected' and s-5<x['policy_step']<=s:
                groups[x['prompt_uid']]=x
    assert {x['policy_step'] for x in groups.values()}==set(range(s-4,s+1))
    rows=[];kept=[];missing=[];detected=set()
    from kernel.wr2_review import bank_spec
    by_uid={r['uid']:r['meta'] for r in bank_spec()['rows']}
    for uid,e in groups.items():
        step=e['policy_step']
        try:
            row=readj(base/'audit_groups'/f'{step}_{uid}.json')
            assert row['key']==e['dataset_key'][0] and row['uid']==uid and row['n']==e['candidates']
            assert bool(row.get('review'))==bool(e.get('bn_review'))
            if row.get('review'):
                meta=by_uid[row['key']]
                assert row['ref']==meta['ref']
            else:
                if row['ref'] not in targets:continue
                meta=targets[row['ref']]
            detected.add(uid)
            assert len(row['tokens'])==e['candidates']
            for i,ids in enumerate(row['tokens']):
                while ids and ids[-1] in (248044,248046):ids.pop()
                text=tok.decode(ids,skip_special_tokens=False)
                rows.append(dict(step=step,prompt=uid,index=i,key=row['key'],ref=row['ref'],
                    source='review' if row.get('review') else 'natural',
                    expected_eps=meta['eps'],expected_momentum=meta['momentum'],cut=len(ids)>=4096,
                    text_sha=hashlib.sha256(text.encode()).hexdigest(),**classify(text,meta)))
        except Exception:missing.append([uid,traceback.format_exc()])
    try:
        keyed={}
        for x in rows:keyed.setdefault((x["prompt"],x["text_sha"]),[]).append(x)
        for step in range(s-4,s+1):
            p,=(base/'format_traces').glob(f'selected_step_{step:06d}_*.json')
            for x in readj(p)['records']:
                if x['uid'] in detected:
                    text=x['response'].removesuffix('<|im_end|>').removesuffix('<|endoftext|>')
                    kept.append(keyed[x['uid'],hashlib.sha256(text.encode()).hexdigest()].pop())
    except Exception:missing.append(['selected',traceback.format_exc()])
    stats=dict(step=s,since=s-4,groups=len(detected),all_groups=len(groups),missing=missing,
        samples=dict(candidates=counts(rows),kept=counts(kept)),
        note="Static only. Unknown is not a pass. eval_momentum tests coefficient match only on detected writes; eval should not update. No control actions.")
    from review_stats import diagnostics
    diagnostics(output,stats,groups,rows,kept,counts)
    atomic(output/f'{s}.details.json',dict(candidates=rows,kept=kept))
    atomic(output/f'{s}.json',stats)
    print(time.ctime(),s,len(rows),len(kept),len(missing),flush=True)
    return stats
def watch():
    from prepare import S,TARGET
    deadline=time.time()+7*86400
    tracker=C/'bn_verified/LATEST'
    tok=None
    for s in range(S+5,TARGET+1,5):
        while not tracker.exists() or int(tracker.read_text())<s:
            if time.time()>deadline:raise TimeoutError(s)
            time.sleep(20)
        if tok is None:
            model=readj(R/'resolved_config.json')['actor_rollout_ref']['model']['path']
            tok=Tokenizer.from_file(str(Path(model)/'tokenizer.json'))
        if (R/'constants'/f'{s}.json').exists() and not readj(R/'constants'/f'{s}.json')['missing']:continue
        try:record_window(s,tok)
        except Exception:
            traceback.print_exc()
            atomic(D/f'observation_{s}_failure.txt',traceback.format_exc())
if __name__=='__main__':
    with (D/'observations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (D/'observations.log').open('a') as stream:
            sys.stdout=sys.stderr=stream
            print('monitoring WR2',time.ctime(),flush=True)
            watch()
