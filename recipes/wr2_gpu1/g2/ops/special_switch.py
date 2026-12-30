"""Dormant. Never signal a driver. Requires a separate, step-bound approval."""
from pathlib import Path
import os,sys,shutil,json,time,subprocess as sp
HERE_NEW=Path(__file__).resolve().parent
NEW=HERE_NEW.parent
OLD=NEW.parent/'wr2_from7000_r3'
RESTORE=sys.argv[1:2]==['restore-old']
if RESTORE:
    sys.path.insert(0,str(OLD/'ops'))
from recover_r2 import (D, R, N, C, G, LINEAGE, TARGET, OLD_RUN, QUEUE, STOP, HERE, LEDGER,
                        sha, readj, atomic, busy, exclusive, stepname, no_driver, checkpoint,
                        available, launch, note, verified, cause, follow_owner)
from seal_r2 import validate
from handoff import check_release,readstep
from ssd_store import pin
OLDPIN='9c8d387d3652fce33ba99db19106374a96ede08e06ca99aeb08bacb772f54e5c'
OBS=NEW.parent/'wr2_segments'
def proof_gate(doc,mode,s):
    assert __debug__ and LINEAGE=='A' and R.name==N.name=='wr2_after6950'
    assert mode in ('switch','restore-old') and 7576<s<TARGET-1 and s%50 and (s+1)%50
    assert doc==dict(order='GO SPECIAL '+mode,step=s,old=OLDPIN,new=sha(NEW/'pins.json'))
    assert sha(OLD/'pins.json')==OLDPIN and (HERE_NEW/'seal.sha').read_text().strip()==doc['new']
    assert os.environ.get('WR2_SMALL_SPECIAL') is None and os.environ['WR2_RUNNABLE']=='1'
    assert D==(OLD if mode=='restore-old' else NEW)
def history(path,s):
    h=readj(path)
    assert 1<=len(h)<3 and h[0]['step']==7561 and h[0]['reason']=='trainer CUDA OOM'
    assert [v['step'] for v in h]==sorted(set(v['step'] for v in h)) and h[-1]['step']<s
    return h
def saved(root,s):
    return readstep(root)==(s,s) and int((root/'bridge_archive_ready').read_text())==s
def request(root,s,driver):
    assert s%50 and (s+1)%50 and saved(root,s-1)
    assert not (root/'ssd_writer_error.txt').exists() and readj(root/'driver_started.json')==driver
    with (root/'staged_collection.jsonl').open('rb') as f:
        f.seek(max(0,f.seek(0,2)-2097152))
        assert any(json.loads(l).get('policy_step')==s for l in f.readlines()[1:] if l.endswith(b'\n'))
    msg=dict(step=s,reason='planned WR2 special audit1',time=time.time(),driver=driver)
    tmp=root/f'.special_{time.time_ns()}'
    atomic(tmp,msg)
    try:
        assert saved(root,s-1)
        os.link(tmp,root/STOP)
    finally:tmp.unlink()
    return msg
def vacant(driver):
    for pid in driver.values():
        if Path('/proc',str(pid)).exists():return False
    return True
def observers():
    assert busy(OBS/'evaluation.lock') and busy(OBS/'constants.lock')
    assert not busy(OBS/'measure/generation.lock')
    assert (Path.home()/'.local/state/drkernel-gpu1-watchdog/paused').is_file()
    assert int((OLD_RUN/'checkpoints/latest_checkpointed_iteration.txt').read_text())==7489
    assert shutil.disk_usage(N).free>65*G and shutil.disk_usage(R).free>100*G
def rollback_gate(root,n,ops,s):
    c=root/'checkpoints'
    assert saved(root,s) and not (ops/'first_verified.json').exists()
    assert not (c/'bn_verified'/f'{s+1}.json').exists()
    for base in (n,n/'milestones',c):
        future=base/stepname(s+1)
        assert not (future/'.ssd_written').exists()
        assert not (future/QUEUE).exists()
        assert not future.exists() or not any(future.iterdir())
    assert not (root/'ssd_writer_error.txt').exists()
def boundaries(s):
    assert saved(R,s) and not (R/'ssd_writer_error.txt').exists()
    assert no_driver() and not busy(C/'.bn_hdd_agent.lock')
    if (R/'driver_started.json').exists():assert vacant(readj(R/'driver_started.json'))
    assert not busy((NEW if RESTORE else OLD)/'ops/controller.lock')
    assert not busy((NEW if RESTORE else OLD)/'ops/recovery.lock')
    assert not busy((NEW if RESTORE else OLD)/'ops/writer.lock')
    observers()
def cut(s):
    from special_replay import check_copy
    old=OLD/'ops'
    assert not any((HERE_NEW/k).exists() for k in ('activated.json','first_verified.json','fallback.json','state.json','recovery_attempts.json'))
    assert busy(old/'controller.lock') and busy(old/'recovery.lock')
    assert not busy(old/'slot_report.lock'), 'retire the r3 report separately after approval'
    driver=readj(R/'driver_started.json')
    assert Path('/proc',str(driver['pid']),'cwd').resolve()==OLD/'drkernel'
    assert b'run_ppo' in Path('/proc',str(driver['pid']),'cmdline').read_bytes()
    ledger=history(old/'recovery_attempts.json',s)
    assert saved(R,s-1) and not (R/STOP).exists()
    checkpoint(s-1)
    with pin(s-1) as cp:check_copy(cp,s-1,legacy_only=True)
    observers()
    intent=request(R,s,driver)
    atomic(HERE_NEW/'intent.json',intent)
    deadline=time.monotonic()+3600
    while True:
        assert time.monotonic()<deadline and max(readstep(R))<=s and readj(R/STOP)==intent
        if (saved(R,s) and vacant(driver) and not busy(old/'controller.lock') and not busy(old/'recovery.lock')
            and no_driver() and not busy(C/'.bn_hdd_agent.lock')):break
        time.sleep(2)
    check_release(R,intent)
    boundaries(s)
    assert ledger==history(old/'recovery_attempts.json',s)
    atomic(LEDGER,ledger)
    assert readj(LEDGER)==ledger
    (HERE/'writer.lock').touch(exist_ok=True)
    (D/'handoff.lock').touch(exist_ok=True)
    with pin(s) as cp:proof=check_copy(cp,s,legacy_only=True)
    checkpoint(s)
    atomic(HERE/'activated.json',dict(time=time.time(),intent=intent,start=s,lineage=LINEAGE,proof=proof))
    note('special verified handoff',step=s)
    sp.run(['screen','-L','-Logfile',str(D/'slot_report.log'),'-dmS','wr2_special_report','bash',
            D/'cpu.sh',HERE/'report_slot.py','watch'],cwd=D,check=True,env={k:v for k,v in os.environ.items() if k!='STY'})
    for _ in range(90):
        if busy(HERE/'slot_report.lock'):break
        time.sleep(1)
    assert busy(HERE/'slot_report.lock')
def restore(s):
    assert RESTORE and D==OLD
    msg=readj(HERE_NEW/'intent.json')
    assert msg['step']==s and msg['reason']=='planned WR2 special audit1'
    rollback_gate(R,N,HERE_NEW,s)
    boundaries(s)
    if (R/STOP).exists():check_release(R,msg)
    history(LEDGER,s)
    with pin(s) as cp:
        import torch
        from kernel.runnable_slot import check_saved
        q=torch.load(cp/QUEUE,map_location='cpu',weights_only=False)
        assert 'special_v1' not in q['wr2_review']['runnable']
        check_saved(q['wr2_review'],s)
    checkpoint(s)
    atomic(HERE_NEW/'fallback.json',dict(step=s,time=time.time()))
    if not busy(HERE/'slot_report.lock'):
        sp.run(['screen','-dmS','wr2_r3_report','bash',D/'cpu.sh',HERE/'report_slot.py','watch'],
               cwd=D,check=True,env={k:v for k,v in os.environ.items() if k!='STY'})
def main():
    assert not (NEW/'TEST_ONLY').exists()
    mode,num=sys.argv[1:]
    s=int(num)
    if mode in ('check','start-paused'):
        from paused_entry import enter
        return enter(mode,s)
    proof_gate(readj(HERE_NEW/f'approval-{mode}-{s}.json'),mode,s)
    validate()
    with exclusive(HERE/'recovery.lock'):
        with exclusive(HERE/'controller.lock'):
            if RESTORE:restore(s)
            else:cut(s)
            while not available():
                assert saved(R,s) and no_driver()
                time.sleep(3)
            boundaries(s)
            if RESTORE:rollback_gate(R,N,HERE_NEW,s)
            else:check_release(R,readj(HERE_NEW/'intent.json'))
            try:
                end=launch(s,None)
                if end==TARGET:
                    note('training complete',step=end)
                    return
                if verified()==s:raise RuntimeError('no first save; review rollback gate')
            except Exception:
                if verified()==s or not cause(R,verified()):raise
        follow_owner()
if __name__=='__main__':main()
