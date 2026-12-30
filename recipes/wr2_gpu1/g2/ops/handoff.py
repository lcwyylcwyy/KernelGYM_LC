"""Offline by default. Only the explicit, independently issued GO can enter main()."""
from recover_r2 import *
from seal_r2 import validate
from replay import replay
from ssd_store import Store,FILES
from milestone import done
from kernel.bn_checkpoint import save_and_mark,wait_release
import torch
OLDROOT=R.with_name('wr2_after6950')
OLDOPS=D.parent/'wr2_segments'
CODE=D.parent/'wr2_both_r2'
TOKEN='GO ROLLBACK 7000'
def readstep(root):
    c=root/'checkpoints'
    return int((c/'bn_verified/LATEST').read_text()),int((c/'latest_checkpointed_iteration.txt').read_text())
def allowed(msg,report):
    assert msg==TOKEN and report['step']==7050 and report['totals'][2]<37
def request_end(root,s,driver):
    assert (s+1)%50 and readstep(root)==(s,s) and readj(root/'driver_started.json')==driver
    assert not (root/'ssd_writer_error.txt').exists()
    msg=dict(step=s+1,reason='planned isolated WR2 7000 rollback',time=time.time(),driver=driver)
    intent=root/f'.r3_{time.time_ns()}'
    atomic(intent,msg)
    os.link(intent,root/STOP)
    return msg
def check_release(root,msg):
    s=msg['step']
    assert readj(root/STOP)==msg and readj(root/'driver_started.json')==msg['driver']
    assert readstep(root)==(s,s) and int((root/'bridge_archive_ready').read_text())==s
    assert f'WR2 stop at verified step {s}' in tail(root/'train.log')
    assert not (root/'ssd_writer_error.txt').exists()
def first(root):
    c=root/'checkpoints'
    rec=readj(c/'bn_verified/7001.json')
    assert rec['step']==7001 and min(readstep(root))>=7001
    assert all(rec['sizes'][k]>0 for k in FILES)
    if root==R:assert rec['ts']>readj(HERE/'activated.json')['time']
    return rec['ts']
def precheck():
    validate()
    assert verified()==latest()==7000 and not (R/'driver_started.json').exists()
    assert not (R/STOP).exists() and not (R/'ssd_writer_error.txt').exists()
    assert shutil.disk_usage(N).free>100*G and shutil.disk_usage(R).free>150*G
    assert int((OLD_RUN/'checkpoints/latest_checkpointed_iteration.txt').read_text())==7489
    assert (Path.home()/'.local/state/drkernel-gpu1-watchdog/paused').is_file()
    rec=readj(OLDROOT/'checkpoints/bn_verified/7000.json')
    assert rec==readj(C/'bn_verified/7000.json')
    assert (C/stepname(S)).resolve()==N/'milestones'/stepname(S)
    assert all(sha(C/stepname(S)/f)==h for f,h in rec['sha256'].items())
    report=checkpoint(7000)
    assert (report['cursor'],report['review_head'],report['hard'],report['pending'])==(117,91,170,1)
    replay(7000)
    assert resolved(7000)==config()
    return report
def simulate():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    report=precheck()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        td=Path(tmp)
        for msg,n in [('',36),(TOKEN,37)]:
            try:allowed(msg,dict(step=7050,totals=[0,0,n]))
            except AssertionError:continue
            raise AssertionError('invalid permission accepted')
        old=td/'old'
        c=old/'checkpoints'
        driver=dict(pid=1,owner=2)
        atomic_path=c/'bn_verified'
        atomic_path.mkdir(parents=True)
        atomic(old/'driver_started.json',driver)
        def setstep(s):
            for f in [c/'latest_checkpointed_iteration.txt',atomic_path/'LATEST',old/'bridge_archive_ready']:atomic(f,str(s))
        setstep(7099)
        try:request_end(old,7099,driver)
        except AssertionError:pass
        else:raise AssertionError('milestone stop')
        setstep(7051)
        msg=request_end(old,7051,driver)
        setstep(7052)
        atomic(old/'train.log','WR2 stop at verified step 7052')
        check_release(old,msg)
        root=td/'new'
        c=root/'checkpoints';c.mkdir(parents=True)
        (td/'nvme').mkdir()
        db=Store(c,td/'nvme',7000,real=False)
        (c/stepname(S)).symlink_to((C/stepname(S)).resolve())
        rec=readj(C/'bn_verified/7000.json')
        meta=readj(C/'bn_verified/7000.json')
        for f in (MODEL,OPT):meta['sizes'][f]=0
        for f in [db.v/'LATEST',c/'latest_checkpointed_iteration.txt']:atomic(f,'7000')
        atomic(db.rec(7000),rec)
        assert db.recover()==7000
        db.release(7000,7002)
        cp=c/stepname(7001)
        try:db.publish(7001)
        except FileNotFoundError:pass
        else:raise AssertionError('published missing checkpoint')
        assert readstep(root)==(7000,7000)
        def save():
            (cp/'actor').mkdir()
            for f in (MODEL,OPT):
                torch.save(torch.ones(8),cp/f)
                meta['sizes'][f]=(cp/f).stat().st_size
            atomic(db.rec(S),meta)
            state=torch.load(c/stepname(S)/EXTRA,map_location='cpu',weights_only=False)
            state['lr_scheduler']['last_epoch']=7001
            torch.save(state,cp/EXTRA)
            q=torch.load(c/stepname(S)/QUEUE,map_location='cpu',weights_only=False)
            q['global_step']=7001
            torch.save(q,cp/QUEUE)
            ds=loader()
            ds.load_state_dict(torch.load(c/stepname(S)/'data.pt',map_location='cpu',weights_only=False))
            next(iter(ds))
            torch.save(ds.state_dict(),cp/'data.pt')
        fake=SimpleNamespace(global_steps=7001,config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(c))),_save_checkpoint=save)
        save_and_mark(fake)
        assert readstep(root)==(7000,7000)
        db.publish(7001);db.release(7001,7002)
        wait_release(c,7001,timeout=2)
        first(root)
        assert check_release(old,msg) is None
    atomic(HERE/'dry_verified.json',dict(time=time.time(),pins=sha(D/'pins.json'),seed=report,sequence=[7051,7052,7000,7001]))
    print('CPU handoff PASS: stop, restore, incomplete veto, 7001 release',flush=True)
def start_observers():
    for script,lock,label in [('constants.py','constants.lock','constants'),('eval_loop.py','evaluation.lock','eval')]:
        assert not busy(HERE/lock)
        sp.run(['screen','-L','-Logfile',str(D/(label+'.log')),'-dmS','wr2_r3_'+label,'bash',D/'cpu.sh',HERE/script],cwd=D,check=True,env={k:v for k,v in os.environ.items() if k!='STY'})
        for i in range(60):
            if busy(HERE/lock):break
            time.sleep(1)
        assert busy(HERE/lock)
def main():raise SystemExit('offline simulation only; switch_slot.py requires a new signed order')
if __name__=='__main__':
    if sys.argv[1:]==['simulate']:simulate()
    else:main()
