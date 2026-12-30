from pause import *
import collections,re
p=HERE/'probe'
def analyze():
    checks={x['primary']:x for x in map(json.loads,(p/'bridge_checks.jsonl').open())}
    out={}
    for t in readj(HERE/'rows.json'):
        code=t['id']
        f=p/f'scores/{code}.json'
        if not f.exists():continue
        tally=collections.Counter()
        answers=readj(f)
        for a in answers:
            k=a['sample']
            rc=readj(p/f'receipts/{code}_{k:02d}_openprimary.json')
            assert rc['answer_sha']==a['answer_sha'] and rc['ref_sha']==t['ref_sha']
            program=rc['code'] or ''
            result=rc['result']
            v=checks[a['task_id']]
            assert v['ref']==t['ref_sha']
            tally['raw']+=int(bool(a['raw']))
            tally['strict']+=int(a['strict'])
            tally['missing_switch']+=int('.training' not in program)
            if a['unresolved']:reason='unresolved'
            elif a['strict']:reason='strict_pass'
            elif not a['compiled']:reason='compile'
            elif not a['runnable']:reason='runtime'
            elif not a['raw']:reason='wrong_primary'
            elif v['verdict']=='primary_fail':reason='primary_audit'
            else:reason=v['verdict']
            tally['cause_'+reason]+=1
            if a['raw'] and not a['unresolved']:
                assert result['metadata']['bn_probe_status']=='applied'
            if v['replay'] and not a['unresolved']:
                for ident in v['replay'].values():
                    assert readj(p/'state'/f"{ident}.json")['result']['task_id']==ident
        assert sum(v for k,v in tally.items() if k.startswith('cause_'))==16
        out[code]=dict(tally)
    return out
if __name__=='__main__':
    data=analyze()
    atomic(HERE/'causes.json',data)
    for i in range(4):
        t=collections.Counter()
        for code,v in data.items():
            if (code-393000)//6==i:t.update(v)
        print(i,dict(t))
