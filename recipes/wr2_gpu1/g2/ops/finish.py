from pause import *
from switch import exclusive
import subprocess
with exclusive(HERE/'prep.lock'):
    while True:
        log=(D/'probe.log').read_text()
        if 'finished Sat' in log or any(line.startswith('finished ') for line in log.splitlines()):break
        if 'Traceback (most recent call last)' in log:raise RuntimeError(log[-500:])
        time.sleep(8)
    for args in ['analyze.py','pack.py','seal_r2.py','check_all.py','test_recover.py','validate_review.py','handoff.py simulate','receipt.py']:
        assert not (HERE/'authorized.json').exists() and not (R/'driver_started.json').exists()
        print(time.ctime(),args,flush=True)
        subprocess.run(['bash',D/'cpu.sh','ops/'+args.split()[0],*args.split()[1:]],cwd=D,check=True)
