"""One owner: follow clean scheduled holds only. Manual recovery requires explicit 'resume STEP'."""
from pause import *
from preflight import resolved,TARGET
from switch import exclusive,busy
from memory_window import watch,record_exit,pending,tail
import progress,threading,subprocess as sp,traceback,zipfile
from types import SimpleNamespace
import pynvml as nv

def note(label,**info):
    data=dict(status=label,time=time.ctime(),**info)
    atomic(HERE/'state.json',data)
    print(data,flush=True)

def checkpoint(s):
    import torch
    from kernel.wr2_review import Review
    assert S<=s<TARGET and latest()==verified()==s
    p=C/stepname(s)
    rec=readj(C/f'bn_verified/{s}.json')
    assert rec['step']==s
    for k in (*INHERIT,QUEUE,'data.pt'):
        assert (p/k).stat().st_size==rec['sizes'][k]>0 and zipfile.is_zipfile(p/k)
    if s>S:
        assert readj(p/'.ssd_written')['step']==s
    def load(k):return torch.load(p/k,map_location='cpu',weights_only=False)
    a=load(EXTRA)
    assert a['rng'] and a['lr_scheduler']['last_epoch']==s and set(a['lr_scheduler']['_last_lr'])=={3e-7}
    q=load(QUEUE)
    assert q['global_step']==s and 'pending_fresh_batches' in q and 'hard_batches' in q
    Review(q['wr2_review'],s+1)
    data=load('data.pt')
    assert 0<=data['_num_yielded']<=20321
    return dict(step=s,cursor=data['_num_yielded'],review_head=q['wr2_review']['head'],
                pending=len(q['pending_fresh_batches']),hard=len(q['hard_batches']))

def grade(n):
    from milestone import done as archived
    db=SimpleNamespace(m=M,rec=lambda i:C/f'bn_verified/{i}.json')
    assert archived(db,n)
    out=progress.out/str(n)
    receipt=readj(out/'grading_done.json')
    assert receipt['step']==n and receipt['branch']==str(D) and receipt['joined']==sha(out/'joined.json')
    panel=readj(out/'panel.json')
    exp=readj(R/f'measure/step{n}/model/export_verified.json')
    assert exp['source']['actor_sha256']==readj(db.rec(n))['sha256'][MODEL]
    assert panel['step']==n and panel['sha']==exp['model_sha256']
    cells=panel['groups']
    assert len(cells)==len({x['id'] for x in cells})==47 and all(x['n']==16 for x in cells)
    j=readj(out/'joined.json')
    assert j['step']==n and progress.lanes(cells)==j['held']
    for k,v in progress.metrics(n).items():
        assert j[k]==json.loads(json.dumps(v)),k
    assert j['retry']==readj(R/f'measure/step{n}/kb/serial.json')['counts']
    return dict(step=n,non_bn=j['other'],strict=j['bn']['strict'],solved4=j['solved4'])

def no_driver():
    return not busy(D/'handoff.lock') and not busy(C/'.archive.lock') and not busy(OLD_RUN.parent/'q35_cufix4000_gpu1offload.lock')

def scheduled(n,s):
    if not own(R,n) or not n<=s<TARGET:return False
    d=readj(R/STOP)
    return (d['driver']==readj(R/'driver_started.json') and d['step']<=s
            and f'WR2 stop at verified step {s}' in tail(R/'train.log')
            and int((R/'bridge_archive_ready').read_text())==s
            and not (R/'ssd_writer_error.txt').exists())

def verify_pause(n,s):
    assert no_driver() and scheduled(n,s) and latest()==verified()==s
    note("scheduled pause",step=s,milestone=n)
    atomic(HERE/f'pause_{n}.json',readj(HERE/'state.json'))
    deadline=time.monotonic()+86400
    while not done(n):
        if (D/f'panel{n}_failure.txt').exists() or not busy(D/'panel7000.lock'):
            raise RuntimeError('evaluation failed or observer missing')
        if time.monotonic()>deadline:raise TimeoutError(n)
        time.sleep(5)
    note('grading complete',result=grade(n))
    assert scheduled(n,s)

def rotate(root,step):
    folder=root/'segments'/f'step{step}_{time.time_ns()}'
    folder.mkdir(parents=True,exist_ok=False)
    for f in ('driver_started.json','train.log','archive.log','chunk_screen.log','heartbeat.json',STOP):
        p=root/f
        if p.exists():p.rename(folder/f)
    return folder

def launch(s,auto,*,rotation=None,first_commit=None):
    from seal_r2 import validate
    validate()
    sealed()
    observers=HERE if LINEAGE=='B' else D.parent/'wr2_segments'
    assert no_driver() and busy(observers/'evaluation.lock') and busy(observers/'constants.lock')
    assert not busy(HERE/'writer.lock')
    assert not (R/'ssd_writer_error.txt').exists() and (Path.home()/'.local/state/drkernel-gpu1-watchdog/paused').is_file()
    # The observer grades concurrently; evaluation is never a training gate.
    report=checkpoint(s)
    # Do not race a surviving driver or an unpublished complete save after a reboot.
    if (R/'driver_started.json').exists():
        for pid in readj(R/'driver_started.json').values():
            proc=Path('/proc',str(pid),'cmdline')
            if proc.exists():
                cmd=proc.read_bytes()
                assert str(D).encode() not in cmd and str(R).encode() not in cmd and b'run_ppo' not in cmd
    for home in (N,N/'milestones'):assert not (home/stepname(s+1)/'.ssd_written').exists()
    assert auto is None
    assert latest()==verified()==s and no_driver()
    folder=rotate(R,s) if rotation is None else rotation()
    cfg=folder/'resume.json'
    atomic(cfg,resolved(s))
    atomic(folder/'proof.json',dict(**report,pins=sha(D/'pins.json'),config=sha(cfg),scheduled=auto))
    note('GPU1 preflight',resume=str(cfg),**report)
    proc=sp.Popen(['bash',HERE/'segment_r2.sh',str(s),cfg],cwd=D)
    def hold(n,reason):
        atomic(R/STOP,dict(step=n,reason=reason,time=time.ctime()))
    def beat(n,free,elapsed):
        atomic(R/'heartbeat.json',dict(step=n,launcher_pid=proc.pid,time=time.ctime(),minimum_free_gib=free,below8=elapsed))
    def guard():
        try:
            nv.nvmlInit()
            device=nv.nvmlDeviceGetHandleByUUID(GPU)
            watch(lambda:nv.nvmlDeviceGetMemoryInfo(device).free,lambda:proc.poll() is None,
                  verified,beat,hold,lambda:pending(R/'train.log'),R)
        except Exception:hold(verified(),traceback.format_exc())
    th=threading.Thread(target=guard,daemon=True)
    th.start()
    last=s
    while proc.poll() is None:
        now=verified()
        if now==s+1 and not (HERE/'first_verified.json').exists() and int((R/'bridge_archive_ready').read_text())==now:
            receipt=readj(C/f'bn_verified/{now}.json')
            assert latest()==now and receipt['step']==now
            atomic(HERE/'first_verified.json',dict(step=now,time=receipt['ts'],branch=LINEAGE,pins=sha(D/'pins.json')))
            if first_commit is not None:
                try:
                    first_commit()
                except Exception:
                    # A report is optional. Keep the driver under supervision even if logging fails.
                    failure=dict(step=now,failed_at=time.ctime(),error=traceback.format_exc())
                    try:atomic(HERE/'first_commit_error.json',failure)
                    except Exception:traceback.print_exc()
                    try:note('first commit report failed; supervising',**failure)
                    except Exception:traceback.print_exc()
        if now!=last:note('training',step=now,launcher=proc.pid);last=now
        time.sleep(2)
    th.join(3)
    if proc.returncode:
        record_exit(R,R/'train.log',0,verified(),proc.returncode)
        raise RuntimeError(('launcher exit',proc.returncode))
    assert no_driver() and latest()==verified()
    return verified()



