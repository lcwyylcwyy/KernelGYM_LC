"""Notifications only. Never request a trainer hold or change the sampler."""
from paths import *
def diagnostics(output,stats,groups,rows,kept,counts):
    # Imported lazily by the existing observer before it persists the window.
    from kernel.wr2_review import bank_spec
    exempt={r['uid'] for r in bank_spec()['rows'] if not r['eps_certified']}
    def summarize(items):
        result=counts(items)
        eligible=[x for x in items if x.get('eps_certified',True)]
        filtered=counts(eligible)
        for k in ('eps','train_eps','eval_eps'):result[k]=filtered[k]
        result['eps_excluded']=len(items)-len(eligible)
        return result
    for x in rows+kept:
        if x['source']=='review' and x.get('key') in exempt:
            x['eps_certified']=False
            for k in ('expected_eps','eps','train_eps','eval_eps'):x[k]=None
    stats['samples']=dict(candidates=summarize(rows),kept=summarize(kept))
    s=stats['step']
    prev=[]
    for step in range(s-5,max(6950,s-25),-5):
        path=output/f'{step}.json'
        if not path.exists():break
        prev.append(readj(path))
    stats['sources']={}
    stats['alerts']=[]
    for name in ('natural','review'):
        block=stats['sources'][name]={}
        for part,all_rows in (('candidates',rows),('kept',kept)):
            section=[x for x in all_rows if x['source']==name]
            defaults=[x for x in section if x['expected_eps']==1e-5]
            eps=counts(defaults)['eps']
            tally=dict(eps)
            used=[s]
            for p in prev:
                if tally['right']+tally['wrong']>=64:break
                used.append(p['step'])
                for k,v in p['sources'][name][part]['default'].items():tally[k]+=v
            n=tally['right']+tally['wrong']
            low=n>=64 and 5*tally['right']<4*n
            block[part]=dict(samples=summarize(section),default=eps,windows=used,
                             guard=tally,decided=n,low=low)
            if low and prev and prev[0]['sources'][name][part]['low']:
                stats['alerts'].append(name+'/'+part)
    if stats['alerts']:
        atomic(output/f'ALERT_eps_{s}.json',dict(step=s,low_twice=stats['alerts'],sources=stats['sources']))
    proposed=sum(bool(x.get('bn_review')) for x in groups.values())
    admitted=sum(bool(x.get('bn_review')) and x.get('accepted',False) for x in groups.values())
    stats['review_share']=dict(proposed=proposed,all_proposed=len(groups),admitted=admitted,all_admitted=20)
    if s%10==0 and prev:
        total={k:v+prev[0]['review_share'][k] for k,v in stats['review_share'].items()}
        a,b,c,d=(total[k] for k in ('proposed','all_proposed','admitted','all_admitted'))
        total.update(since=s-9,step=s,proposed_share=a/b,admitted_share=c/d)
        assert a<=30 and c<=5
        atomic(output/f'review_{s}.json',total)
        print(f'[COMPUTED] {s-9}-{s} review proposed {a}/{b} ({a/b:.2%}), admitted {c}/{d} ({c/d:.2%})')
        lines=['# WR2 BN 专项复习占比','', '[KNOWN] 提议按独立题组统计，同一题组追加候选不重复计数。自然 BN 归入全量题。','']
        for f in sorted(output.glob('review_????.json')):
            x=readj(f)
            lines.append("[COMPUTED] {since}-{step}: 提议 {proposed}/{all_proposed} ({proposed_share:.2%})，入组 {admitted}/{all_admitted} ({admitted_share:.2%})。".format(**x))
        atomic(output/'review_share.md','\n\n'.join(lines)+'\n')
