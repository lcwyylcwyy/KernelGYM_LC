import json, os, subprocess as sp, sys, time
from pathlib import Path as P
D=P(__file__).resolve().parent
GPU='GPU-c3f56bd5-f39b-9469-eece-14dad2a09604'
py='/home/lingc1/anaconda3/envs/qwen35-drkernel-sft-cu132/bin/python'
old='/home/lingc1/training_runs/rl_profiler_snapshots/cccc3fb4a925ea02ced5cc9e597640ae49f971c09fc302ea5d5c8d7be56189a8'
assert os.nice(0)==19
for tag in sys.argv[1:]:
    assert tag in ('old','fixed','leak')
    for _ in range(450):
        mem=int(sp.check_output(['nvidia-smi','-i',GPU,'--query-gpu=memory.free','--format=csv,noheader,nounits'],timeout=5))
        if mem>=46500:break
        time.sleep(2)
    else:raise RuntimeError('no headroom')
    suffix='_'+str(time.time_ns())
    env=dict(os.environ,RUN_SUFFIX=suffix,PATH=str(P(py).parent)+':/usr/local/cuda/bin:/usr/bin:/bin',PYTHONNOUSERSITE='1')
    log=D/f'run_{tag}{suffix}.log'
    print(time.ctime(),tag,mem,log,flush=True)
    with log.open('x') as stream:
        sp.run(['timeout','-k','4s','294s',py,'-Bu','leak.py' if tag=='leak' else 'case_gpu.py',tag,old if tag=='old' else str(D/'candidate')],env=env,stdout=stream,stderr=sp.STDOUT,check=True)
    print('Done',tag,flush=True)
