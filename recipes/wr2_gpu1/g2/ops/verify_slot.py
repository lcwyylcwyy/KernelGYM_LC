from pause import *
import subprocess as sp
assert not os.environ.get('CUDA_VISIBLE_DEVICES') and LINEAGE=='B'
sealed()
pin=sha(D/'pins.json')
checks=[]
for name in ['test_switch.py','A:test_switch.py','test_practice.py','check_all.py','test_recover.py','validate_review.py','report_slot.py test','handoff.py simulate']:
    print('START',name,time.ctime())
    code=name.removeprefix('A:')
    env=dict(os.environ,WR2_R3_LINEAGE='A' if name.startswith('A:') else 'B')
    sp.run(['bash',D/'cpu.sh',*('ops/'+code).split()],cwd=D,env=env,check=True)
    checks.append(name)
sealed()
assert pin==sha(D/'pins.json')
atomic(HERE/'tested.json',dict(time=time.ctime(),pins=pin,checks=checks))
print('PASS',pin)

