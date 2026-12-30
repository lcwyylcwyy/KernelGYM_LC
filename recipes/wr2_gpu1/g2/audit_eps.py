"""Read-only CPU audit. Do not import candidate programs, or substitute it for the profiler."""
from paths import *
import ast,re,math
from collections import Counter
def eps_path(src,target,train):
    try:
        root=ast.parse(src)
        cls=next(c for c in root.body if isinstance(c,ast.ClassDef) and c.name=='ModelNew')
        funcs={n.name:n for n in root.body if isinstance(n,ast.FunctionDef)}
        funcs.update({'self.'+n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)})
        env={}
        values=[];bindings=[];seen=set()
        def number(n,e):
            if n is None:return None
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):return n.value
            if isinstance(n,ast.Name) or isinstance(n,ast.Attribute):return e.get(ast.unparse(n))
            if isinstance(n,ast.Call) and ast.unparse(n.func)=='float' and n.args:return number(n.args[0],e)
            return None
        def bind(f,call,e):
            args=[a.arg for a in f.args.args]
            defaults=f.args.defaults
            ne=dict(env)
            for k,a in zip(args[len(args)-len(defaults):],defaults):ne[k]=number(a,e)
            if args[:1]==['self']:args=args[1:]
            if call:
                for k,a in zip(args,call.args):ne[k]=number(a,e)
                for kw in call.keywords:
                    if kw.arg:ne[kw.arg]=number(kw.value,e)
            return ne
        def fun_name(n):
            name=n.func
            return ast.unparse(name.value if isinstance(name,ast.Subscript) else name)
        ini=funcs.get('self.__init__')
        if ini:
            env.update(bind(ini,None,{}))
            for n in ast.walk(ini):
                if not isinstance(n,ast.Assign):continue
                k=ast.unparse(n.targets[0]);v=n.value
                if isinstance(v,ast.Call) and 'BatchNorm' in fun_name(v):
                    arg=next((a.value for a in v.keywords if a.arg=='eps'),v.args[1] if len(v.args)>1 else None)
                    env[k+'.eps']=number(arg,env) if arg is not None else 1e-5
                else:env[k]=number(v,env)
        def path(name,e,depth,active=False):
            if depth>7 or len(seen)>64:return
            f=funcs[name]
            key=name,tuple(sorted((k,v) for k,v in e.items() if 'eps' in k.lower()))
            if key in seen:return
            seen.add(key)
            def visit(n):
                if isinstance(n,ast.If):
                    cond=ast.unparse(n.test)
                    selected=None
                    if re.fullmatch(r'(not )?self(\.\w+)?\.training',cond):selected=train!=cond.startswith('not ')
                    elif re.fullmatch(r'(not )?\w+\.is_cuda',cond):selected=not cond.startswith('not ')
                    elif re.search(r'numel\(\) == 0|n_elements == 0|block_size <= 0',cond):selected=False
                    if selected is not None:
                        for m in n.body if selected else n.orelse:visit(m)
                        return
                if isinstance(n,ast.Assign):
                    for k in n.targets:
                        if isinstance(k,ast.Name):e[k.id]=number(n.value,e)
                if isinstance(n,ast.Call):
                    fn=fun_name(n)
                    if fn in funcs:
                        child=bind(funcs[fn],n,e)
                        scope=active or bool(re.search('batch_?norm|(?:^|_)bn(?:_|$)|normaliz',fn,re.I))
                        if name=='self.forward' and 'scale' in fn and not scope:return
                        if scope and name=='self.forward':
                            for k in funcs[fn].args.args:
                                if 'eps' in k.arg.lower():bindings.append([fn,n.lineno,child.get(k.arg)])
                        path(fn,child,depth+1,scope)
                    if fn.startswith('self.') and fn+'.eps' in env:
                        values.append([fn,n.lineno,env[fn+'.eps']])
                    if (active or name=='self.forward') and fn.split('.')[-1] in ('sqrt','rsqrt') and n.args:
                        arg=n.args[0]
                        if isinstance(arg,ast.BinOp) and isinstance(arg.op,ast.Add):
                            res=[number(a,e) for a in (arg.left,arg.right)]
                            nums=[x for x in res if x is not None and 0<=x<=.1]
                            values.append([name,n.lineno,nums[0] if len(nums)==1 else None])
                for m in ast.iter_child_nodes(n):visit(m)
            for stmt in f.body:visit(stmt)
        path('self.forward',env.copy(),0)
        uniq={v[-1] for v in values}
        got=next(iter(uniq)) if len(uniq)==1 else None
        return dict(eps=got,right=None if got is None else math.isclose(got,target,abs_tol=0,rel_tol=1e-7),
                    reads=values,passed=bindings)
    except (SyntaxError,StopIteration,RecursionError,AttributeError,KeyError,TypeError,ValueError) as exc:
        return dict(eps=None,right=None,reads=[],passed=[],reason=type(exc).__name__)

def eval_eps(step):
    loc=R/f'measure/step{step}/kb'
    answers={}
    for row in map(json.loads,(loc/'train/first/evaluations.jsonl').open()):
        problem=row['problem_id']
        if problem not in (11,15,33,39,41,52,72,73,77,84,97):continue
        code=row['kernel_extraction'].get('kernel_code') or ''
        e=row['evaluation']
        md=e.get('metadata') or {}
        trials=(md.get('correctness_report') or {}).get('trials') or []
        failure=next(((r.get('trial'),r.get('status')) for r in trials if 'fail' in str(r.get('status'))),None)
        result={k:eps_path(code,1e-5,k=='train') for k in ('train','eval')}
        result.update(problem=problem,sample=row['sample_id'],sha=row['response_sha256'],
            failure=failure,error=e.get('error_code'),raw=e.get('correctness'),message=str(e.get('error_message') or '')[-170:])
        answers.setdefault(problem,[]).append(result)
    assert len(answers)==11 and all(sorted(r['sample'] for r in answers[i])==list(range(8)) for i in answers)
    counts={i:{k:dict(right=sum(x[k]['right'] is True for x in arr),unknown=sum(x[k]['right'] is None for x in arr),
        wrong=sum(x[k]['right'] is False for x in arr)) for k in ('train','eval')} for i,arr in sorted(answers.items())}
    out=D/'intermediate'/f'eps_{step}.json'
    atomic(out,dict(counts=counts,records=answers,source=sha(loc/'train/first/evaluations.jsonl')))
    return counts
if __name__=='__main__':
    n=int(sys.argv[1])
    eval_eps(n)
    for p,records in sorted(readj(D/'intermediate'/f'eps_{n}.json')['records'].items(),key=lambda x:int(x[0])):
        print(p,*[[a[k]['eps'] for a in sorted(records,key=lambda x:x['sample'])] for k in ('train','eval')])
