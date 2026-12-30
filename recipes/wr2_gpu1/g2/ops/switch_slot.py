"""No automatic decision. One authenticated, post-regrade handoff to either lineage."""
from handoff import *
from ssd_store import pin
A='GO RUNNABLE FROM LATEST'
def gate(msg,report,branch):
    assert report['step']==7050 and len(report['rows'])==11
    if branch=='B':allowed(msg,report)
    else:assert branch=='A' and msg==A
def permission():
    report=HERE/'analysis7050/summary.json'
    msg,=sys.argv[1:]
    gate(msg,readj(report),LINEAGE)
    auth=HERE/'authorized.json'
    assert auth.stat().st_mtime>=report.stat().st_mtime
    assert readj(auth)==dict(order=msg,pins=sha(D/'pins.json'),result=sha(report))
    assert readj(HERE/'dry_verified.json')['pins']==sha(D/'pins.json')
    assert readj(HERE/'tested.json')['pins']==sha(D/'pins.json')
    assert not any((HERE/f).exists() for f in ['activated.json','first_verified.json','fallback.json'])
    assert readj(OLDOPS/'eval7050/grading_done.json')['joined']==sha(OLDOPS/'eval7050/joined.json')
    assert int((OLDROOT/'checkpoints/milestone_checkpoints/global_step_7050/.archive_complete').read_text())==7050
    assert not busy(OLDOPS/'measure/generation.lock')
    assert busy(OLDOPS/'constants.lock') and busy(OLDOPS/'evaluation.lock')
    assert int((OLD_RUN/'checkpoints/latest_checkpointed_iteration.txt').read_text())==7489
    assert (Path.home()/'.local/state/drkernel-gpu1-watchdog/paused').is_file()
    validate()
    sp.run(['bash',OLDOPS/'r2_cpu.sh','seal_r2.py','check'],check=True)
    assert shutil.disk_usage(N).free>100*G and shutil.disk_usage(R).free>150*G
    if LINEAGE=='B':precheck()
    else:
        assert R==OLDROOT
        replay(verified())
def quarantine(c,n,s):
    # Writer rejected first save before publication; keep the failed files for diagnosis.
    assert readstep(c.parent)==(s,s) and (s+1)%50
    stamp=str(time.time_ns())
    dest=n/stepname(s+1)
    assert not (c/'bn_verified'/f'{s+1}.json').exists()
    if dest.exists() and any(dest.iterdir()):
        assert dest.resolve()==dest and (c/dest.name).readlink()==dest
        dest.rename(n/('.r3-incomplete-'+stamp))
        dest.mkdir()
    error=c.parent/'ssd_writer_error.txt'
    if error.exists():error.rename(error.with_name('r3_failure_'+stamp+'.txt'))
def fallback(old,s,detail):
    assert not (HERE/'first_verified.json').exists() and no_driver()
    assert readstep(OLDROOT)==(old,old) and not busy(OLDROOT/'checkpoints/.archive.lock')
    atomic(HERE/'fallback.json',dict(restore=old,attempt=s,branch=LINEAGE,reason=detail,time=time.time()))
    if LINEAGE=='A':quarantine(C,N,s)
    env={k:v for k,v in os.environ.items() if k not in ('WR2_R3_LINEAGE','WR2_RUNNABLE')}
    os.execve('/bin/bash',['bash',str(OLDOPS/'r2_cpu.sh'),'../wr2_from7000_r3/ops/return_r2.py','restore',str(old)],env)
def switch():
    permission()
    driver=readj(OLDROOT/'driver_started.json')
    assert Path(f"/proc/{driver['pid']}/cwd").resolve()==CODE/'drkernel'
    while True:
        assert busy(OLDOPS/'controller.lock') and busy(OLDOPS/'recovery.lock')
        s,t=readstep(OLDROOT)
        assert 7050<=s<TARGET-2
        if s==t and (s+1)%50 and (s+2)%50:
            with (OLDROOT/'staged_collection.jsonl').open('rb') as f:
                f.seek(max(0,f.seek(0,2)-2097152))
                if any(json.loads(l).get('policy_step')==s+1 for l in f.readlines()[1:] if l.endswith(b'\n')):break
        time.sleep(3)
    permission_short=readj(HERE/'authorized.json')
    assert permission_short['order']==sys.argv[1] and sha(D/'pins.json')==permission_short['pins']
    intent=request_end(OLDROOT,s,driver)
    while busy(OLDOPS/'controller.lock') or busy(OLDOPS/'recovery.lock'):time.sleep(1)
    check_release(OLDROOT,intent)
    old=s+1
    origin=old if LINEAGE=='A' else 7000
    with exclusive(HERE/'controller.lock'):
        try:
            assert no_driver() and not busy(OLDROOT/'checkpoints/.archive.lock')
            replay(origin)
            checkpoint(origin)
            atomic(HERE/'activated.json',dict(time=time.time(),intent=intent,start=origin,lineage=LINEAGE))
            if LINEAGE=='B':start_observers()
            sp.run(['screen','-L','-Logfile',str(D/'slot_report.log'),'-dmS','wr2_r3_report','bash',D/'cpu.sh',HERE/'report_slot.py','watch'],cwd=D,check=True,env={k:v for k,v in os.environ.items() if k!='STY'})
            while not available():time.sleep(3)
            check_release(OLDROOT,intent)
            end=launch(origin,None)
            if end==TARGET:return
            if verified()==origin:raise RuntimeError('ended before first verified save')
        except Exception:
            if verified()==origin and not (HERE/'first_verified.json').exists():
                fallback(old,origin,traceback.format_exc())
            if not cause(R,verified()):raise
    follow_owner()
if __name__=='__main__':
    assert sys.argv[1:] in ([TOKEN],[A])
    with exclusive(HERE/'recovery.lock'):switch()

