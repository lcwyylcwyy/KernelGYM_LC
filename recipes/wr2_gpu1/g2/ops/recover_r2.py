"""WR2 only. Never signal a trainer. Require positive evidence from this launch."""
from resume_r2 import *
from preflight import evaluator
import re
LEDGER=HERE/'recovery_attempts.json'
LIMIT=80000
def available():
    nv.nvmlInit()
    try:
        dev=nv.nvmlDeviceGetHandleByUUID(GPU)
        if nv.nvmlDeviceGetMemoryInfo(dev).free < LIMIT*1024**2:return False
        workers=Path('/home/lingc1/training_runs/rl_profiler_split_20261124/correct_'+POOL+'/workers.tsv')
        parents={int(x.split()[1]) for x in workers.read_text().splitlines() if x.split()[2]==GPU}
        assert len(parents)==10
        for p in nv.nvmlDeviceGetComputeRunningProcesses(dev):
            if evaluator(p.pid):continue
            try:ppid=int(Path('/proc',str(p.pid),'stat').read_text().rsplit(')',1)[1].split()[1])
            except FileNotFoundError:continue
            if ppid not in parents:return False
        return True
    finally:nv.nvmlShutdown()

def cause(root,s):
    driver=root/'driver_started.json'
    if not driver.exists() or (root/'ssd_writer_error.txt').exists():return None
    start=driver.stat().st_mtime
    log=tail(root/'train.log')
    if re.search(r'(?i)failed (?:to )?(?:save|write)|no space left|PytorchStreamWriter|(?:in |/)(?:_save_checkpoint|save_checkpoint|save_and_mark)\b|SSD writer exited|unexpected pos|input/output error',log):return None
    if (root/STOP).exists():
        d=readj(root/STOP)
        stamp=d.get('time',0)
        if isinstance(stamp,str):stamp=time.mktime(time.strptime(stamp))
        if not (d.get('reason','').startswith('GPU1 free < 8 GiB for ') and stamp>=int(start) and (root/STOP).stat().st_mtime>=start and
                f'WR2 stop at verified step {s}' in log):return None
        if any(p.stat().st_mtime>=start and readj(p)['length_s']>=600 for p in root.glob(f"mem_sustained_{d['step']}_*.json")):
            return 'sustained memory guard'
        return None
    if not re.search(r'(?m)^(?:\x1b\[[0-9;]*m|\([^\n)]*pid=\d+\)|\s)*(?:torch\.(?:cuda\.)?OutOfMemoryError: CUDA out of memory|RuntimeError: CUDA out of memory)',log):return None
    if any(p.stat().st_mtime>=start and readj(p)['exit_code'] not in (0,74) for p in root.glob(f'trainer_oom_{s}_*.json')):
        return 'trainer CUDA OOM'
    return None

def permit(s,history,reason):
    return bool(reason) and len(history)<3 and all(a['step']<s for a in history)
def follow_owner():
    while busy(HERE/'controller.lock'):time.sleep(3)
    with exclusive(HERE/'controller.lock'):
        while True:
            s=verified()
            assert latest()==s and no_driver() and int((R/'bridge_archive_ready').read_text())==s
            if s==TARGET and not (R/STOP).exists() and readj(HERE/'state.json')['status']=='training complete':return
            assert 7000<=s<TARGET
            history=readj(LEDGER) if LEDGER.exists() else []
            why=cause(R,s)
            if not permit(s,history,why):raise RuntimeError(('not eligible',s,why,len(history)))
            note("waiting for GPU1 headroom",step=s,reason=why,threshold_MiB=LIMIT)
            while not available():time.sleep(5)
            assert cause(R,s)==why and no_driver() and verified()==s
            checkpoint(s)
            atomic(LEDGER,history+[dict(step=s,time=time.time(),reason=why)])
            try:
                end=launch(s,None)
                if end==TARGET and not (R/STOP).exists():
                    note('training complete',step=end)
                    return
            except Exception:
                atomic(HERE/f'exit_{s}.json',dict(detail=traceback.format_exc()))
                if not cause(R,verified()):raise
if __name__=='__main__':
    with exclusive(HERE/'recovery.lock'):
        try:
            sealed()
            follow_owner()
        except Exception:
            note('manual recovery required',detail=traceback.format_exc())
            raise

