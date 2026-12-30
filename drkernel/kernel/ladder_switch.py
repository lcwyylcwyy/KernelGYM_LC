"""L3-L5 only. Veto train passes using frozen switch checks, never credit replay kernels."""
import ast,hashlib,re,uuid
from functools import lru_cache
from types import SimpleNamespace
from kernel.small_policy import RUN

@lru_cache(None)
def helpers(snap):
    code=(snap/'bn_dual.py').read_text()
    assert hashlib.sha256(code.encode()).hexdigest()=='e53107413655ade1ec8aa29805e899712bcadf6ba241eb65985bc3c7c50225cb'
    f=[ast.get_source_segment(code,x) for x in ast.parse(code).body
       if isinstance(x,ast.FunctionDef) and x.name in ('set_trial','check_buffers')]
    assert len(f)==2
    return '\n\n'.join(f)

def eval_case(source,cls,constructor=False):
    if constructor:
        return source+f'''

class _LadderEval({cls}):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.eval()
{cls} = _LadderEval
'''
    return source+f'''

class _LadderEval({cls}):
    def __init__(self):
        super().__init__()
        self.eval()
{cls} = _LadderEval
'''

@lru_cache(None)
def named_helpers(snap, alias):
    if alias == 'norm':
        return helpers(snap)
    assert alias.isidentifier() and not alias.startswith('_')
    tree=ast.parse(helpers(snap))
    hits=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Attribute) and node.attr=='norm' and ast.unparse(node.value)=='model':
            node.attr=alias
            hits+=1
        if (isinstance(node,ast.Call) and ast.unparse(node.func)=='getattr'
                and ast.unparse(node.args[0])=='candidate' and node.args[1].value=='norm'):
            node.args[1].value=alias
            hits+=1
    assert hits==3
    return ast.unparse(tree)

def switched(ref,code,snap,task=None):
    # Exactly one instance across six calls. The reference and candidate both use the signed order.
    rr=ref+'''

class _LadderRef(Model):
    _ladder_i = 0
    def forward(self, x):
        self.train(self._ladder_i % 6 not in (0,3))
        self._ladder_i += 1
        return super().forward(x)
Model = _LadderRef
'''
    cl=next(c for c in ast.parse(ref).body if isinstance(c,ast.ClassDef) and c.name=='Model')
    oracle=ast.get_source_segment(ref,cl).replace('class Model(', 'class _LadderOracle(',1)
    if (task or {}).get('source')=='supply':
        import textwrap
        oracle=('def _supply_factory():\n    import torch.nn.functional as F\n    import math\n'
                +textwrap.indent(oracle,'    ')+'\n    return _LadderOracle\n_LadderOracle = _supply_factory()\n')
    alias=(task or {}).get('alias','norm')
    inspect=named_helpers(snap,alias)
    # Reference and candidate are initialized with the same CPU seed. Construct
    # the oracle first without advancing that stream, including Linear/Conv.
    init="""        super().__init__()
        self._oracle_bn_v2 = _LadderOracle()"""
    if (task or {}).get('projection'):
        init="""        with torch.random.fork_rng(devices=[]):
            oracle = _LadderOracle()
        super().__init__()
        self._oracle_bn_v2 = oracle"""
    cc=code+'\n\nimport torch\nimport torch.nn as nn\n'+inspect+'\n'+oracle+'''

class _LadderReplay(ModelNew):
    def __init__(self):
'''+init+'''
        self._ladder_i = 0
    def forward(self, x):
        expected = self._oracle_bn_v2
        train = set_trial(expected, self, "switch", self._ladder_i % 6, {})
        self._ladder_i += 1
        expected(x.clone())
        out = super().forward(x)
        err = check_buffers(expected,self,train)
        if err:
            raise RuntimeError("BN_BRIDGE_STATE:"+err)
        return out
ModelNew = _LadderReplay
'''
    if (task or {}).get('constructor'):
        assert task['source'] in ('harder','supply') and task['state']=='both'
        prefix,replay=cc.rsplit('class _LadderReplay(ModelNew):',1)
        for before,after in [('def __init__(self):','def __init__(self,*args,**kwargs):'),
                            ('super().__init__()','super().__init__(*args,**kwargs)'),
                            ('_LadderOracle()','_LadderOracle(*args,**kwargs)')]:
            assert replay.count(before)==1
            replay=replay.replace(before,after)
        cc=prefix+'class _LadderReplay(ModelNew):'+replay
    return rr,cc

@lru_cache(None)
def client():
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(RUN/'resolved_config.json').reward_model
    assert cfg.turn1_semantic_coverage_reward.coverage_floor==.95
    return SimpleNamespace(reward_config=cfg)

async def both_modes(payload,res,submit,task,snap):
    from kernel.rewards.reward_client import KernelRewardClient
    assert task['rung'] in ('3','4','5','R4','RF4','RF3','RF2','RF1','RM2','RM1','RMC','7b')
    if task['rung']=='7b':
        assert task['state']=='both' and task['projection'] in ('Linear','Conv2d')
    def grade(x):
        return KernelRewardClient.calculate_reward_turn1_quality(client(),x)
    if not grade(res)['success']:return 'primary_fail',None
    ids={}
    ref,code=payload['reference_code'],payload['kernel_code']
    ctor=task.get('constructor',False)
    for name,(r,c) in [('eval',(eval_case(ref,'Model',ctor),eval_case(code,'ModelNew',ctor))),
                        ('switch',switched(ref,code,snap,task))]:
        ids[name]='bn2_'+name+'_'+uuid.uuid4().hex
        try:
            x=await submit(dict(payload,reference_code=r,kernel_code=c,task_id=ids[name],use_reference_cache=False))
        except Exception:
            return 'unresolved',ids
        if not x or x.get('task_id')!=ids[name] or x.get('status') in ('timeout','cancelled'):
            return 'unresolved',ids
        md=x.get('metadata') or {}
        msg=str(md.get('runtime_error') or x.get('error_message') or '')
        issue=re.findall(r'BN_BRIDGE_STATE:((?:incorrect|missing_or_invalid)_\w+)',msg)
        if issue:return issue[-1],ids
        if x.get('status')!='completed' or grade(x)['infrastructure_failure']:return 'unresolved',ids
        if not x.get('correctness'):return 'incorrect_'+name,ids
        expected=('(5 / 5)','not_applicable') if name=='eval' else ('(6 / 6)','applied')
        if (md.get('correctness_trials'),md.get('bn_probe_status'))!=expected:
            return 'unresolved',ids
        if name=='eval':
            if not grade(x)['success']:return 'incorrect_eval_audit',ids
            coverage=res['metadata']['triton_semantic_coverage']
            other=md['triton_semantic_coverage']
            for k in ('op_coverage','byte_coverage'):
                coverage[k]=min(coverage[k],other[k])
            if min(coverage['op_coverage'],coverage['byte_coverage'])<.95:return 'incorrect_eval_coverage',ids
    return 'pass',ids
