"""For certified general references only. Preserve explicit super(Model, self)."""
def wrap(source,cls,constructor=True):
    assert cls in ('Model','ModelNew') and constructor
    return source+f'''

def _wr2_install_eval_391(cls):
    original = cls.__init__
    def _wr2_eval_391(self, *a, **kw):
        original(self, *a, **kw)
        self.eval()
    cls.__init__ = _wr2_eval_391
_wr2_install_eval_391({cls})
'''

import json,uuid,time,hashlib,re
from kernel.small_policy import ROOT,RUN
from functools import lru_cache

@lru_cache(None)
def eligible():
    return frozenset(json.loads((ROOT/'eligible.json').read_bytes()))

async def check(payload,res,submit,h):
    if h not in eligible():return res
    from kernel.ladder_switch import client
    from kernel.rewards.reward_client import KernelRewardClient
    raw=bool(res.get('correctness'))
    verdict='primary_fail'
    ident=None
    if raw:
        verdict='unresolved'
        if res.get('task_id')==payload['task_id'] and payload.get('bn_input_probe'):
            ident='wr2e_'+uuid.uuid4().hex
            req=dict(payload,task_id=ident,use_reference_cache=False,
                     reference_code=wrap(payload['reference_code'],'Model'),
                     kernel_code=wrap(payload['kernel_code'],'ModelNew'))
            try:other=await submit(req)
            except Exception:other=None
            if other and other.get('task_id')==ident and other.get('status')=='completed':
                grade=KernelRewardClient.calculate_reward_turn1_quality(client(),other)
                meta=other.get('metadata') or {}
                errors=' '.join(str(other.get(k,'')) for k in ('error_message','error_code'))+' '+str(meta)
                if not grade['infrastructure_failure'] and not re.search(r'out[ _]?of[ _]?memory|\bOOM\b|ALLOC_FAILED|TIMEOUT_ERROR|timed out|cancelled',errors,re.I):
                    if not other.get('correctness'):verdict='incorrect_eval'
                    elif meta.get('correctness_trials')=='(5 / 5)' and meta.get('bn_probe_status')=='not_applicable':
                        cov=meta.get('triton_semantic_coverage') or {}
                        verdict='pass' if grade['success'] and min(cov.get('op_coverage',0),cov.get('byte_coverage',0))>=.95 else 'incorrect_eval_audit'
    row=dict(time=time.time(),ref=h,primary=payload['task_id'],eval_id=ident,raw=raw,verdict=verdict)
    with (RUN/'general_dual_r2.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    if verdict in ('primary_fail','pass'):return res
    return dict(res,correctness=False,status='cancelled' if verdict=='unresolved' else 'completed',
                error_message='BN_GENERAL:'+verdict)

