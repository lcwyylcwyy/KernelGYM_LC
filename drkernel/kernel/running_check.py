"""Extra state checks can only veto the candidate's original result."""
import ast, re, uuid
from kernel.ladder_switch import helpers

def replay_train(ref,code,snap,counter):
    cl, = [node for node in ast.parse(ref).body if isinstance(node,ast.ClassDef) and node.name=='Model']
    oracle=ast.get_source_segment(ref,cl).replace('class Model(', 'class _RunningReference(',1)
    return code+'\n\nimport torch\nimport torch.nn as nn\n'+helpers(snap)+'\n'+oracle+f'''

class _RunningReplay(ModelNew):
    def __init__(self):
        super().__init__()
        self._bn_running_reference = _RunningReference()

    def forward(self,x):
        expected = self._bn_running_reference
        expected(x.clone())
        result = super().forward(x)
        issue = check_buffers(expected,self,True)
        if issue and ({bool(counter)} or not issue.endswith('_num_batches_tracked')):
            raise RuntimeError('BN_BRIDGE_STATE:'+issue)
        return result
ModelNew = _RunningReplay
'''

async def check_running(payload,submit,task,snap):
    tid='bnrun_'+uuid.uuid4().hex
    code=replay_train(payload['reference_code'],payload['kernel_code'],snap,task['state']=='count')
    try:
        r=await submit(dict(payload,task_id=tid,kernel_code=code,use_reference_cache=False))
    except Exception:
        return 'unresolved',tid
    if not r or r.get('task_id')!=tid or r.get('status') in ('timeout','cancelled'):
        return 'unresolved',tid
    md=r.get('metadata') or {}
    message=str(md.get('runtime_error') or r.get('error_message') or '')
    errors=re.findall(r'BN_BRIDGE_STATE:((?:incorrect|missing_or_invalid)_\w+)',message)
    if errors:return errors[-1],tid
    if r.get('status')!='completed':return 'unresolved',tid
    if not r.get('correctness'):return 'incorrect_replay_output',tid
    complete=(md.get('correctness_trials'),md.get('bn_probe_status'))==('(6 / 6)','applied')
    return ('pass' if complete else 'unresolved'),tid
