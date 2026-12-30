"""Read-only lock inventory; never try to take an active lock."""
import os,sys,subprocess,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).absolute().parent))
import swap as s
print(time.ctime(),s.marker(),s.read(s.RUN/'driver_started.json'))
paths=[v.trainer/x for v in (s.OLD,s.NEW) for x in ('ops/controller.lock','ops/recovery.lock','ops/slot_report.lock','ops/writer.lock','handoff.lock')]
paths.extend([s.RUN/'checkpoints'/x for x in ('.archive.lock','.bn_hdd_agent.lock')])
paths.extend(s.OBS/x for x in ('evaluation.lock','constants.lock','measure/generation.lock'))
paths.extend([s.OLD.helper['PORT_LOCK'],s.RUN.parents[1]/'runs/q35_cufix4000_gpu1offload.lock'])
paths.extend([v.idle/'receipts/watch.lock' for v in (s.OLD,s.NEW)])
paths.extend([v.boot/'state/recover.lock' for v in (s.OLD,s.NEW)])
owners={}
for line in P('/proc/locks').read_text().splitlines():
    x=line.split()
    if x[1]=='FLOCK':owners[x[5]]=int(x[4])
for p in paths:
    if not p.exists():
        print(p,'absent')
        continue
    k=p.stat()
    pid=owners.get('%02x:%02x:%d'%(os.major(k.st_dev),os.minor(k.st_dev),k.st_ino))
    print(p,pid or 'free',os.getpriority(os.PRIO_PROCESS,pid) if pid and P('/proc',str(pid)).exists() else '')
for line in subprocess.check_output(['screen','-ls'],text=True).splitlines():
    if any(x in line for x in ('.wr2_', '.idle_release')):print(line)
