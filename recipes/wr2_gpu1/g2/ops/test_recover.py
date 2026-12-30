from recover_r2 import *
from memory_window import record_exit
sealed()
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    d=Path(tmp)
    atomic(d/'driver_started.json',dict(pid=100,owner=200))
    log=d/'train.log'
    for line in ['candidate runtime CUDA out of memory','torch.OutOfMemoryError: CUDA out of memory']:
        atomic(log,line)
        assert not cause(d,7001)
    record_exit(d,log,0,7001,1)
    assert cause(d,7001)=='trainer CUDA OOM'
    atomic(log,'in _save_checkpoint\ntorch.OutOfMemoryError: CUDA out of memory')
    assert not cause(d,7001)
    atomic(d/STOP,dict(step=7000,time=time.time(),reason='scheduled evaluation'))
    atomic(log,'WR2 stop at verified step 7001')
    assert not cause(d,7001)
    atomic(d/STOP,dict(step=7000,time=time.time(),reason='GPU1 free < 8 GiB for 600.1s'))
    assert not cause(d,7001)
    atomic(d/'mem_sustained_7000_1.json',dict(length_s=600.1))
    assert cause(d,7001)=='sustained memory guard'
    atomic(d/STOP,dict(step=7000,time=time.ctime(),reason='GPU1 free < 8 GiB for 600.1s'))
    assert cause(d,7001)=='sustained memory guard'
    atomic(d/STOP,dict(step=7000,time=time.ctime(time.time()-3600),reason='GPU1 free < 8 GiB for 600.1s'))
    assert not cause(d,7001)
    atomic(d/STOP,dict(step=7000,time=time.ctime(),reason='GPU1 free < 8 GiB for 600.1s'))
    atomic(d/'ssd_writer_error.txt','failed')
    assert not cause(d,7001)
    assert permit(7001,[dict(step=7000)],'yes')
    assert not permit(7000,[dict(step=7000)],'yes')
    assert not permit(7003,[dict(step=i) for i in range(7000,7003)],'yes')
    assert not permit(7003,[],None)
print("guard, CUDA OOM, stale/other stop, save error, duplicate, limit PASS")

