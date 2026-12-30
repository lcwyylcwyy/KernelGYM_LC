"""Single private pool. The production memory reader and replacement code run unchanged."""
from case_gpu import *
import multiprocessing as mp,asyncio,pickle
loop=mod._persistent_worker_loop
def instrument(*args):
    global LEAK
    import torch
    dev=handle()
    free=nv.nvmlDeviceGetMemoryInfo(dev).free
    assert free>=45<<30 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction((1690<<20)/torch.cuda.get_device_properties(0).total_memory,0)
    execute=mod._execute_task_in_worker
    def inject(*a,**kw):
        global LEAK
        verdict=execute(*a,**kw)
        with (OUT/'original.pkl').open('xb') as f:pickle.dump(verdict,f)
        LEAK=torch.empty(1_600_000_000,device='cuda:0',dtype=torch.uint8)
        LEAK.fill_(1)
        print("injected",os.getpid(),LEAK.nbytes,flush=True)
        return verdict
    mod._execute_task_in_worker=inject
    loop(*args)
class Logs(logging.Handler):
    def emit(self,r):
        if 'retire_after_grade' in r.getMessage():events.append(r.getMessage())
events=[]
async def test():
    assert os.nice(0)==19
    dev=handle()
    free=nv.nvmlDeviceGetMemoryInfo(dev).free
    print("free",free,"UUID",GPU,flush=True)
    assert free>=45<<30
    start=time.monotonic()
    peak=[0]
    stop=threading.Event()
    def guard():
        while not stop.wait(.05):
            try:
                rows=nv.nvmlDeviceGetComputeRunningProcesses(dev)
                pids=[r for r in rows if (Path('/proc')/str(r.pid)).exists() and
                      int((Path('/proc')/str(r.pid)/'stat').read_text().rsplit(')',1)[1].split()[1])==os.getpid()]
                peak[0]=max(peak[0],sum(q.usedGpuMemory for q in pids))
                assert len(pids)<=1 and peak[0] < 2_750_000_000 and time.monotonic()-start<278
            except (FileNotFoundError,ProcessLookupError):continue
            except BaseException:
                for p in mp.active_children():p.kill()
                os._exit(44)
    monitor=threading.Thread(target=guard,daemon=True)
    monitor.start()
    mod._persistent_worker_loop=instrument
    mod.logger.addHandler(Logs())
    pool=mod.SubprocessWorkerPool(0,1,'private_leak',4)
    try:
        first=pool.idle_workers[0].process
        got=await pool.execute_task(payload,timeout=150)
        second=pool.idle_workers[0].process
        with (OUT/'original.pkl').open('rb') as f:original=pickle.load(f)
        assert got==original and got['success'] and got['result']['correctness']
        assert not first.is_alive() and first.exitcode==0 and not used(dev,first.pid)
        assert first.pid!=second.pid and second.is_alive()
        assert pool.total_workers_restarted==1 and len(events)==1
        assert 'pid='+str(first.pid)+' ' in events[0] and ' bytes=' in events[0]
        after=int(events[0].split(' bytes=')[1])
        idle=used(dev,second.pid)
        assert 2e9<after<3e9 and 0<idle<=2e9 and peak[0]<3e9
        report=dict(free=free,first=first.pid,second=second.pid,exited=first.exitcode,events=events,
            total=after,peak=peak[0],new_idle=idle,same_result=got==original,correct=got['result']['correctness'],
            replaced=pool.total_workers_restarted,elapsed=time.monotonic()-start)
        (OUT/'proof.json').write_text(json.dumps(report))
        print('PASS',report,flush=True)
    finally:
        await pool.shutdown()
        stop.set()
        monitor.join(2)
        assert not mp.active_children()
if __name__=='__main__':asyncio.run(test())
