"""Only service this branch; never reap any other run."""
from milestone import *
import traceback
assert not os.environ.get("CUDA_VISIBLE_DEVICES") and __debug__
with (C/'.bn_hdd_agent.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    os.nice(12)
    subprocess.run(["ionice","-c","3","-p",str(os.getpid())],check=True)
    db=Store(C,N,6999)
    while True:
        try:
            for s in backlog(db):
                if not done(db,s):archive(db,s)
                retire(db,s)
            with (C/'.archive.lock').open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:
                    if all(s==available(C) and done(db,s) for s in backlog(db)):break
        except Exception:
            atomic(R/"copy_alert.txt",time.ctime()+"\n"+traceback.format_exc())
            time.sleep(60)
        time.sleep(5)

