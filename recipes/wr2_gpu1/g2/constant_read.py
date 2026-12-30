"""Static evidence only: do not execute candidate code. Unknown is not a pass."""
from audit_eps import eps_path
import ast,math,re
from kernel.kernel_response_protocol import extract_kernel_code
def close(a,b):
    return type(a) in (int,float) and math.isclose(a,b,rel_tol=1e-6,abs_tol=0)
def ident(x):return ast.unparse(x)
def constant_flags(src,meta):
    tree=ast.parse(src)
    model=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='ModelNew')
    funcs={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
    funcs.update({'self.'+f.name:f for f in model.body if isinstance(f,ast.FunctionDef)})
    base={}
    # Respect explicit arguments supplied by get_init_inputs, not the candidate defaults.
    init=funcs.get('self.__init__')
    values=meta.get('args',[])
    if init:
        names=[n.arg for n in init.args.args[1:]]
        defaults=dict(zip(names[len(names)-len(init.args.defaults):],init.args.defaults))
        for k,v in zip(names,values):
            if type(v) in (float,int,bool):defaults[k]=ast.Constant(v)
        for key in reversed(names):
            if key not in defaults:break
            try:base[key]=ast.literal_eval(defaults[key])
            except Exception:pass
        first=next((i for i in range(len(names)+1) if all(k in defaults for k in names[i:])),len(names))
        init.args.defaults=[defaults[k] for k in names[first:]]
    def num(x,env):
        if isinstance(x,ast.Constant) and type(x.value) in (int,float):return x.value
        if isinstance(x,(ast.Name,ast.Attribute)):return env.get(ident(x))
        if isinstance(x,ast.Call) and ident(x.func) in ('float','tl.full','torch.tensor','tl.load') and x.args:
            return num(x.args[1] if ident(x.func)=='tl.full' and len(x.args)>1 else x.args[0],env)
        if isinstance(x,ast.BinOp) and isinstance(x.op,ast.Sub):
            a,b=num(x.left,env),num(x.right,env)
            if a is not None and b is not None:return a-b
    if init:
        for stmt in ast.walk(init):
            if not isinstance(stmt,ast.Assign):continue
            x=stmt.value
            k=ident(stmt.targets[0])
            if isinstance(x,ast.Call) and 'BatchNorm' in ident(x.func):
                m=next((a.value for a in x.keywords if a.arg=='momentum'),x.args[2] if len(x.args)>2 else ast.Constant(.1))
                base[k+'.momentum']=num(m,base)
            else:base[k]=num(x,base)
    src=ast.unparse(tree)
    ep=[eps_path(src,meta['eps'],k)['right'] for k in [True,False]]
    mom=[];unbiased=[]
    seen=set()
    def follow(name,env,depth=0):
        if depth>9 or len(seen)>90:return
        mark=(name,tuple(sorted((k,v) for k,v in env.items() if 'mom' in k.lower() and type(v) in (int,float))))
        if mark in seen:return
        seen.add(mark)
        aliases={}
        def depends(expr,visited):
            yield expr
            if isinstance(expr,ast.Name) and expr.id in aliases and expr.id not in visited:
                visited.add(expr.id)
                yield from depends(aliases[expr.id],visited)
            for child in ast.iter_child_nodes(expr):
                yield from depends(child,visited)
        def inspect_update(kind,expr):
            nodes=list(depends(expr,set()))
            coeffs=[]
            for node in nodes:
                if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
                    for side in (node.left,node.right):
                        val=num(side,env)
                        if type(val) in (int,float) and 0<val<1:coeffs.append(val)
            if coeffs:
                m=meta['momentum']
                mom.append(any(close(v,m) for v in coeffs) and any(close(v,1-m) for v in coeffs))
            if kind=='var':
                for x in nodes:
                    if isinstance(x,ast.BinOp) and isinstance(x.op,(ast.Div,ast.FloorDiv)):
                        den=aliases.get(x.right.id,x.right) if isinstance(x.right,ast.Name) else x.right
                        if isinstance(den,ast.BinOp) and isinstance(den.op,ast.Sub) and num(den.right,env)==1:
                            unbiased.append(True)
                    if isinstance(x,ast.Call) and ident(x.func).endswith(('.var','.var_mean')):
                        for kw in x.keywords:
                            if kw.arg in ('unbiased','correction') and isinstance(kw.value,ast.Constant):
                                unbiased.append(kw.value.value==1)
        def visit(node):
            if isinstance(node,ast.If):
                test=ident(node.test)
                if re.fullmatch(r'(not )?self(\.\w+)?\.training|(not )?\w+\.is_cuda',test):
                    for child in node.orelse if test.startswith('not ') else node.body:visit(child)
                    return
            if isinstance(node,ast.Assign):
                for k in node.targets:
                    if isinstance(k,ast.Name):
                        aliases[k.id]=node.value
                        env[k.id]=num(node.value,env)
            if isinstance(node,ast.Call):
                fn=ident(node.func.value if isinstance(node.func,ast.Subscript) else node.func)
                if fn in funcs:
                    f=funcs[fn]
                    keys=[k.arg for k in f.args.args if k.arg!='self']
                    sub=base.copy()
                    for k,arg in zip(keys[len(keys)-len(f.args.defaults):],f.args.defaults):sub[k]=num(arg,env)
                    for k,arg in zip(keys,node.args):sub[k]=num(arg,env)
                    for kw in node.keywords:
                        if kw.arg:sub[kw.arg]=num(kw.value,env)
                    follow(fn,sub,depth+1)
                if fn=='tl.store' and len(node.args)>1:
                    dest=ident(node.args[0]).lower()
                    if 'running' in dest or re.match(r'r[vm]_?ptr',dest):
                        inspect_update('var' if 'var' in dest or dest.startswith('rv') else 'mean',node.args[1])
                if fn.endswith('.copy_') and 'running_' in fn and node.args:
                    inspect_update('var' if 'running_var' in fn else 'mean',node.args[0])
            for child in ast.iter_child_nodes(node):visit(child)
        for stmt in funcs[name].body:visit(stmt)
    follow('self.forward',base.copy())
    def all_ok(seq):return False if False in seq else True if seq and None not in seq else None
    return dict(eps=all_ok(ep),train_eps=ep[0],eval_eps=ep[1],momentum=all_ok(mom),unbiased=all_ok(unbiased))
def flags(text,meta):
    try:return constant_flags(extract_kernel_code(text) or '',meta)
    except (SyntaxError,StopIteration,TypeError,ValueError,AttributeError,KeyError,RecursionError,IndexError,OverflowError):
        return dict.fromkeys(['eps','train_eps','eval_eps','momentum','unbiased'])
