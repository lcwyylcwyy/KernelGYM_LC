"""Use the unchanged GPU1 preflight and, only for residual worker caches, tiny health checks."""
from prepare import *
import subprocess as sp
import httpx
import pynvml as nv

def check():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==GPU and not (R/"driver_started.json").exists()
    assert latest()==S and readj(R/"resolved_config.json")==config()
    assert readj(D/"pins.json")==seal()
    assert readj(R/"launch_manifest.json")["config_sha256"]==sha(R/"resolved_config.json")
    assert shutil.disk_usage(N).free>65*G and shutil.disk_usage(R).free>100*G
    assert shutil.disk_usage("/dev/shm").free>=4*G
    nv.nvmlInit()
    dev=nv.nvmlDeviceGetHandleByUUID(GPU)
    worker_file=Path("/home/lingc1/training_runs/rl_profiler_split_20261124/correct_"+POOL+"/workers.tsv")
    parents={int(x.split()[1]) for x in worker_file.read_text().splitlines() if x.split()[2]==GPU}
    assert len(parents)==10
    try:
        with httpx.Client(timeout=65,trust_env=False) as c:
            for i in range(40):
                if nv.nvmlDeviceGetMemoryInfo(dev).free>=80000*1024**2:break
                pids=nv.nvmlDeviceGetComputeRunningProcesses(dev)
                if not pids or not all(int(Path("/proc",str(p.pid),"stat").read_text().rsplit(")",1)[1].split()[1]) in parents for p in pids):break
                status=c.get("http://127.0.0.1:18277/health").raise_for_status().json()
                if status["status"]!="healthy" or status["active_tasks"]:break
                payload=dict(task_id="wr2_resume6950_health_"+str(time.time_ns()),reference_code="""import torch
import torch.nn as nn
class Model(nn.Module):
    def forward(self,x): return x+1
def get_inputs(): return [torch.randn(256,device="cuda")]
def get_init_inputs(): return []
""",kernel_code="""import torch
import torch.nn as nn
import triton
import triton.language as tl
@triton.jit
def _plus_one(x,y):
    idx=tl.arange(0,256)
    tl.store(y+idx,tl.load(x+idx)+1.0)
class ModelNew(nn.Module):
    def forward(self,x):
        y=torch.empty_like(x)
        _plus_one[(1,)](x,y)
        return y
""",backend="triton",num_correct_trials=1,num_perf_trials=1,timeout=45,entry_point="Model",
                    reference_backend="torch_compile",is_valid=True,run_correctness=True,run_performance=False,
                    measure_performance=False,run_triton_detection=True,enable_triton_detection=True,
                    detect_decoy_kernel=True,enable_profiling=False,force_refresh=True,use_reference_cache=False)
                print(time.ctime(),"residual cache health check",i,flush=True)
                assert c.post("http://127.0.0.1:18277/evaluate",json=payload).raise_for_status().json()["correctness"]
    finally:nv.nvmlShutdown()
    sp.run([PY,"-B",READY,"trainer",POOL,SNAP],check=True,timeout=100)

if __name__=="__main__":check()
