"""CPU process tests. Run with -IB. No service/socket, live task or accelerator."""
import asyncio, importlib.util, os, time, sys, logging, json, multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
from types import ModuleType
D=Path(__file__).resolve().parent
SNAP=D/'candidate'
os.environ['CUDA_VISIBLE_DEVICES']='GPU-fake'
for k in list(os.environ):
    if k.startswith('KERNELGYM_'): del os.environ[k]
os.environ['KERNELGYM_MEMORY_ADMISSION_ENABLED']='0'
def module(name,src=None):
    if src:
        spec=importlib.util.spec_from_file_location(name,SNAP/'kernelgym/worker'/src)
        m=importlib.util.module_from_spec(spec)
    else: m=ModuleType(name)
    sys.modules[name]=m
    if src: spec.loader.exec_module(m)
    return m
module("kernelgym")
module("kernelgym.worker")
module("kernelgym.worker.memory_admission","memory_admission.py")
module("kernelgym.backend").get_backend=lambda name:name
module("kernelgym.toolkit").get_toolkit=lambda name:Fake()
torch=module('torch')
torch.cuda=module('torch.cuda')
torch.device=lambda *_:'cpu'
torch.zeros=lambda *a,**kw:[0]
torch.cuda.init=torch.cuda.synchronize=torch.cuda.set_device=lambda *a:None
if os.getenv('PROOF_INITFAIL')=='Y':
    def broken_init():
        raise RuntimeError('injected bootstrap failure')
    torch.cuda.init=broken_init
pool=module('private_pool','subprocess_pool.py')
payload=json.loads((D/'old_result.json').read_text())['result']
class Fake:
    def evaluate(self,data,**kw):
        global mode
        mode=data['kind']
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        with open(data['trace'],'a') as f: print(mode,file=f)
        if mode in ('cancel','timeout'): time.sleep(.8)
        if mode=='cuda': raise RuntimeError("CUDA illegal memory access")
        if mode=='bad': raise ValueError('ordinary failure')
        if mode=='unpicklable':return dict(correctness=False,bad=lambda:None)
        return payload.copy()
def cleanup(*a):
    global dropped
    dropped=not {'task_data','result','task_error'}.intersection(sys._getframe(1).f_locals)
def read(uuid):
    assert uuid=='GPU-fake' and dropped
    if mode=='fail': raise OSError('no NVML')
    if mode=='delayed': time.sleep(.45)
    if mode=='stuck':time.sleep(.8)
    if mode in ('high','replace','postfail','initfail'):return 2000000001
    return 2000000000 if mode=='equal' else 708837376
pool._aggressive_gpu_cleanup=cleanup
pool._process_gpu_bytes=read
class Records(logging.Handler):
    def emit(self,record):
        if 'retire_after_grade' in record.getMessage():messages.append(record.getMessage())
messages=[]
pool.logger.addHandler(Records())
pool.logger.setLevel(logging.WARNING)
async def check(kind):
    messages.clear()
    p=pool.SubprocessWorkerPool(0,1,'private_cpu',4)
    trace=D/('cpu_grades_%s_%s'%(os.getpid(),kind))
    async def grade(mode,timeout=5):
        r=await p.execute_task(dict(task_id='cpu',toolkit='a',backend_adapter='b',kind=mode,trace=str(trace)),timeout=timeout)
        if mode=='unpicklable':
            assert r==dict(success=False,worker_exiting=True,error_type='ResultSerializationError',
                           cuda_error=False,error_message='Unable to serialize grading result',traceback=''),r
        elif mode in ('bad','cuda'):
            assert set(r)==({'success','error_type','error_message','traceback','cuda_error','worker_exiting'}|({'profiling_error'} if mode=='cuda' else set()))
            assert not r['success'] and r['cuda_error']==r['worker_exiting']==(mode=='cuda')
        else: assert r==dict(success=True,result=payload,worker_exiting=False),r
    try:
        expected=[kind]
        if not p.idle_workers:await p.start()
        old=p.idle_workers[0].process
        if kind=='unpicklable':
            start=time.monotonic()
            await grade(kind,15)
            assert time.monotonic()-start<5 and not old.is_alive()
            await grade('next');expected+=['next']
        elif kind=='timeout':
            try: await grade(kind,.25)
            except TimeoutError: pass
            else: raise AssertionError()
        elif kind=='cancel':
            t=asyncio.create_task(grade(kind,2))
            for i in range(100):
                if trace.exists(): break
                await asyncio.sleep(.01)
            t.cancel()
            try: await t
            except asyncio.CancelledError: pass
            else: raise AssertionError()
        elif kind=='initfail':
            real=pool.PersistentWorker._start_worker
            def broken(obj):
                os.environ['PROOF_INITFAIL']='Y'
                try:real(obj)
                finally:del os.environ['PROOF_INITFAIL']
            with patch.object(pool.PersistentWorker,'_start_worker',broken):
                await grade(kind)
            assert not old.is_alive() and not p.workers and not mp.active_children()
            await grade('next');expected+=['next']
        elif kind=='replace':
            with patch.object(pool,'PersistentWorker',side_effect=RuntimeError('reject creation')):
                await grade(kind)
            assert not old.is_alive() and not p.workers
            await grade('next');expected+=['next']
        elif kind=='postfail':
            with patch.object(p,'_restart_worker',side_effect=RuntimeError('retire raised')):
                await grade(kind)
            await grade('next');expected+=['next']
        elif kind=='four':
            expected*=4
            for i in range(4):
                assert old.is_alive()
                await grade(kind)
        elif kind=='delayed':await grade(kind,.25)
        elif kind=='stuck':
            with patch.object(pool,'_CLEANUP_TIMEOUT',.12):await grade(kind,.25)
        else:await grade(kind)
        changed=kind not in ('low','equal','bad','delayed')
        assert p.total_workers_restarted==int(changed),p.total_workers_restarted
        new=p.idle_workers[0].process
        assert len(p.idle_workers)==len(p.workers)==1 and not p.busy_workers
        assert [c.pid for c in mp.active_children()]==[new.pid]
        assert (new.pid!=old.pid)==changed and old.is_alive()!=changed
        assert trace.read_text().splitlines()==expected
        assert len(messages)==int(kind in ('high','replace','fail','stuck','postfail','initfail')),messages
        print('PASS',kind,old.pid,new.pid,'attempts',len(expected),'live',len(mp.active_children()),*messages,flush=True)
    finally:
        await p.shutdown()
        assert not mp.active_children()
async def main():
    for k in 'unpicklable low equal high fail replace postfail initfail timeout cuda four cancel delayed stuck bad'.split():
        await check(k)
if __name__=='__main__':asyncio.run(main())
