"""A state replay can veto a primary pass. Never replace its coverage or decoy decision."""
import hashlib,json,re,sys,uuid
from pathlib import Path
from kernel.small_policy import ROOT,RUN,PINS
from kernel.t_state import instrument_t3,t_trials
B=ROOT.parent/'small_probe/bridge6550'
sys.path.insert(0,str(B))
try:
    from state_probe import instrument, SNAP
finally:
    sys.path.remove(str(B))
assert hashlib.sha256((B/'state_probe.py').read_bytes()).hexdigest()=='9d66543cd407010c50accc015eb9aa1af8a0878aa53cd27f27717678b3c89f9b'
assert hashlib.sha256((SNAP/'bn_dual.py').read_bytes()).hexdigest()=='e53107413655ade1ec8aa29805e899712bcadf6ba241eb65985bc3c7c50225cb'
source=(ROOT/'training_bridge.json').read_bytes()
assert hashlib.sha256(source).hexdigest()==PINS['training_bridge.json']
TASKS={x['ref_sha']:x for x in json.loads(source)}
extra=ROOT/'extra_review_r2.json'
if extra.is_file():
    for row in json.loads(extra.read_bytes()):
        assert row['state']=='both' and row['ref_sha'] not in TASKS
        assert hashlib.sha256(row['reference'].strip().encode()).hexdigest()==row['ref_sha']
        TASKS[row['ref_sha']]=row
def fingerprint(src):return hashlib.sha256(src.strip().encode()).hexdigest()

async def gate(payload,res,submit):
    task=TASKS.get(fingerprint(payload['reference_code']))
    if not task:
        from kernel.dual_general import check
        return await check(payload,res,submit,fingerprint(payload['reference_code']))
    md=res.get('metadata') or {}
    mode=task['state']
    raw=bool(res.get('correctness'))
    verdict='primary_fail' if not raw else 'pass'
    check_id=None
    if raw:
        if res.get('task_id')!=payload['task_id'] or not payload.get('bn_input_probe'):
            verdict='missing_identity'
        elif (task['rung'].startswith('T') or task['rung'] in ('M4','MV4','N4')) and not t_trials(md):
            verdict='incomplete_trials'
        elif not task['rung'].startswith(('S','T')) and task['rung'] not in ('M4','MV4','N4') and md.get('correctness_trials')!='(6 / 6)':
            verdict='incomplete_trials'
        elif (mode in ('both','output','moments','count') and md.get('bn_probe_status')!='applied'):
            verdict='incomplete_trials'
        elif mode in ('moments','count'):
            from kernel.running_check import check_running
            verdict,check_id=await check_running(payload,submit,task,SNAP)
        elif mode=='both':
            from kernel.ladder_switch import both_modes
            verdict,check_id=await both_modes(payload,res,submit,task,SNAP)
        elif mode in ('train','switch'):
            seq=['eval','train','train','eval','train','train'] if mode=='switch' else ['train']*6
            if md.get('bn_dual_mode')!=mode or md.get('bn_dual_trials')!=seq:
                verdict='missing_native_check'
        elif mode in ('replay','unchanged'):
            check_id='bns_state_'+uuid.uuid4().hex
            if mode=='unchanged':
                wrapped=instrument_t3(payload['kernel_code'],task)
            else:
                wrapped=instrument(payload['kernel_code'],dict(task,rung='4' if task['rung']=='3' else task['rung']))
            try:
                check=await submit(dict(payload,task_id=check_id,kernel_code=wrapped,use_reference_cache=False))
            except Exception as e:
                check={'error_message':str(e)}
            extra=check.get('metadata') or {}
            msg=str(extra.get('runtime_error') or check.get('error_message') or '')
            match=re.findall(r'BN_BRIDGE_STATE:((?:incorrect|missing_or_invalid)_\w+)',msg)
            if check.get('task_id')!=check_id:verdict='unresolved'
            elif match:verdict=match[-1]
            elif not (check.get('status')=='completed' and check.get('correctness') and
                      (t_trials(extra) if mode=='unchanged' else extra.get('correctness_trials')=='(6 / 6)')):
                verdict='unresolved'
    record=dict(primary=payload['task_id'],replay=check_id,ref=task['ref_sha'],mode=mode,raw=raw,verdict=verdict)
    with (RUN/'bridge_checks.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    if verdict in ('primary_fail','pass'):return res
    mismatch=verdict.startswith(('incorrect_','missing_or_invalid_'))
    return dict(res,correctness=False,status='completed' if mismatch else 'cancelled',error_message='BN_BRIDGE:'+verdict)
