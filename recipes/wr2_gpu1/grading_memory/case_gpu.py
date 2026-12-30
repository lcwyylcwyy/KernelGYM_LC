"""Offline micro-replay. One real spawned worker, no service and no Redis."""
import os,sys,json,time,threading,hashlib,gc,logging,weakref
from pathlib import Path
import pynvml as nv
D=Path(__file__).resolve().parent
GPU="GPU-c3f56bd5-f39b-9469-eece-14dad2a09604"
TAG=sys.argv[1]
assert TAG in ('old','new','fixed','leak')
ROOT=Path(sys.argv[2]).resolve()
OUT=D/('measure_'+TAG+os.environ.get('RUN_SUFFIX',''))
if __name__=='__main__' or TAG=='leak':OUT.mkdir(exist_ok=__name__!='__main__')
for key in ('TMP','TEMP','TMPDIR','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','LOG_DIR','KERNELGYM_STAGE_REFERENCE_CACHE_DIR','XDG_CACHE_HOME'):
    dest=OUT/key
    dest.mkdir(exist_ok=True)
    os.environ[key]=str(dest)
os.environ.update(CUDA_VISIBLE_DEVICES=GPU,CUDA_DEVICE_ORDER='PCI_BUS_ID',KERNELGYM_MEMORY_ADMISSION_ENABLED='0',
                  TORCHINDUCTOR_COMPILE_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUDA_HOME='/usr/local/cuda')
for k in ('TRITON_USAGE_DETECTION','TRITON_AUDIT_FAIL_CLOSED','TRITON_CAUSAL_CHECK','TRITON_FALLBACK_AUDIT',
          'TRITON_FULL_FALLBACK_DECOY','TRITON_SEMANTIC_COVERAGE','STAGE_VALIDATION','TIERED_FAIL_FAST'):
    os.environ['KERNELGYM_'+k]='1'
os.environ.update(KERNELGYM_STAGE_VALIDATION_MODE='active',KERNELGYM_STAGE_REFERENCE_CACHE='0')
sys.path.insert(0,str(ROOT))
from kernelgym.worker import subprocess_pool as mod
assert Path(mod.__file__).resolve().is_relative_to(ROOT)
REF="""import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self,n,c):
        super().__init__()
    def forward(self, x, y):
        return nn.functional.cross_entropy(x,y)
def get_inputs():
    return [torch.randn(8192,1024),torch.randint(1024,(8192,))]
def get_init_inputs():
    return [8192,1024]
"""
CODE="""import torch
import torch.nn as nn
import triton
import triton.language as tl
@triton.jit
def _cross_entropy_kernel(x,y,z,C:tl.constexpr):
    i=tl.program_id(0)
    v=tl.load(x+i*C+tl.arange(0,C))
    mx=tl.max(v,0)
    d=tl.sum(tl.exp(v-mx),0)
    target=tl.load(y+i)
    tl.store(z+i,mx+tl.log(d)-tl.load(x+i*C+target))
@triton.jit
def _mean(x,z,N:tl.constexpr):
    tl.store(z,tl.sum(tl.load(x+tl.arange(0,N)),0)/N)
class ModelNew(nn.Module):
    def __init__(self,n,c):
        super().__init__()
    def forward(self,x,y):
        n,c=x.shape
        a=torch.empty(n,dtype=x.dtype,device=x.device)
        z=torch.empty((),dtype=x.dtype,device=x.device)
        _cross_entropy_kernel[(n,)](x,y,a,c)
        _mean[(1,)](a,z,n)
        return z
"""
payload=dict(task_id='memory_local_kernel',base_task_id='memory_local',toolkit='kernelbench',
             backend_adapter='kernelbench',backend='triton',reference_code=REF,kernel_code=CODE,
             task_type='kernel_evaluation',num_correct_trials=5,run_correctness=True,run_performance=False,
             enable_triton_detection=True,run_triton_detection=True,enable_profiling=False,measure_performance=False,
             bn_input_probe=True,stage_write_credit=True,resources={'stage_credit_protocol':'sampled_write_v3'})
def handle():
    nv.nvmlInit()
    return nv.nvmlDeviceGetHandleByUUID(GPU)
def used(dev,pid):
    for r in nv.nvmlDeviceGetComputeRunningProcesses(dev):
        if r.pid==pid:return r.usedGpuMemory
    return 0
def child(*args):
    import torch
    dev=handle()
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction((1024<<20)/torch.cuda.get_device_properties(0).total_memory,0)
    old=mod._aggressive_gpu_cleanup
    done=False
    def measure(i):
        nonlocal done
        if done:return old(i)
        done=True
        def sample():
            return [torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),used(dev,os.getpid())]
        before=sample()
        old(i)
        after=sample()
        data=dict(pid=os.getpid(),before=before,after=after,torch_peak=torch.cuda.max_memory_reserved(),
                  tensors=[],loop_refs=sorted(set(sys._getframe(1).f_locals)&{'result','task_data','task_error'}))
        for v in gc.get_objects():
            if type(v) in (torch.Tensor,torch.nn.Parameter) and v.is_cuda:
                data['tensors'].append([str(v.dtype),list(v.shape),v.untyped_storage().nbytes()])
        data['after_inspection']=sample()
        (OUT/'sample.json').write_text(json.dumps(data))
    mod._aggressive_gpu_cleanup=measure
    mod._persistent_worker_loop(*args)
if __name__=='__main__':
    import multiprocessing as mp
    dev=handle()
    ctx=mp.get_context('spawn')
    rq=ctx.Queue();tq=ctx.Queue()
    p=ctx.Process(target=child,args=('private_memprobe',0,tq,rq))
    free=nv.nvmlDeviceGetMemoryInfo(dev).free
    print('free',free,'gpu',GPU,'root',ROOT)
    assert free>=45<<30
    deadline=time.monotonic()+280
    p.start()
    peak=[0]
    guards=[]
    def guard():
        while p.is_alive():
            try:
                m=used(dev,p.pid)
                peak[0]=max(peak[0],m)
                if m>2450<<20 or time.monotonic()>deadline:raise RuntimeError('probe limit')
            except Exception as e:
                guards.append(str(e));p.kill();return
            time.sleep(.05)
    t=threading.Thread(target=guard,daemon=True);t.start()
    try:
        init=rq.get(timeout=65);print(init);assert init['status']=='READY'
        print('baseline',used(dev,p.pid))
        tq.put(payload)
        reply=rq.get(timeout=165)
        if isinstance(reply,bytes):reply=mp.reduction.ForkingPickler.loads(reply)
        (OUT/'response.json').write_text(json.dumps(reply,default=str,indent=1))
        print('primary',str(reply)[:320])
        if TAG!='old':
            count,err=rq.get(timeout=12)
            print('cleanup message',count,err)
            assert not err and 0<count<=2_000_000_000
        for _ in range(150):
            if (OUT/'sample.json').exists():break
            time.sleep(.05)
        time.sleep(.6)
        obs=json.loads((OUT/'sample.json').read_text())
        obs.update(peak_nvml=peak[0],idle_nvml=used(dev,p.pid),guards=guards,free=free)
        print('observed',str(obs)[:630])
        (OUT/'observed.json').write_text(json.dumps(obs))
        assert not guards and peak[0]<3_000_000_000 and reply['success'] and reply['result']['correctness']
    finally:
        tq.put({'command':'SHUTDOWN'});p.join(6)
        if p.is_alive():p.kill();p.join()
        t.join(2);print('exit',p.exitcode,'peak',peak)
