"""Offline builder; fail on overwrites. No change to any active path."""
from pathlib import Path as P
import hashlib as h, difflib, json, os, shutil, subprocess
D=P(__file__).resolve().parent
H=D.parent
O=P('/home/lingc1/training_runs/rl_profiler_snapshots/cccc3fb4a925ea02ced5cc9e597640ae49f971c09fc302ea5d5c8d7be56189a8')
A=P('/home/lingc1/cc_bn_dualmode_20261221/deploy')
L=D/'deploy'
B,I=H/'boot_special_a2r1b_20261229',H/'idle_special_a2r1b_20261230'
b,i=H/'boot_gm2_20261230_staged',H/'idle_gm2_20261230_staged'
file='kernelgym/worker/subprocess_pool.py'
def sha(p):return h.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    with p.open('x') as f:f.write(data)
def sums(p):return {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()}
def digest(m):
    return h.sha256(''.join(f'{v}  {k}\n' for k,v in m.items() if k.startswith('kernelgym/') and k.endswith('.py')).encode()).hexdigest()
def diff(src,dst):
    return ''.join(difflib.unified_diff(src.read_text().splitlines(True),dst.read_text().splitlines(True),str(src),str(dst)))
if __name__=='__main__':
    U=D/'candidate'
    old,new=sums(O),sums(U)
    assert old.keys()==new.keys() and [k for k in old if old[k]!=new[k]]==[file] and digest(old)==O.name
    assert all(not f.is_symlink() and not os.access(f,os.W_OK) for f in [U,*U.rglob('*')])
    N=D/'snapshots'/digest(new)
    N.parent.mkdir()
    shutil.copytree(U,N)
    assert sums(N)==new
    write(D/'unchanged.sha256',''.join(f'{v}  {k}\n' for k,v in old.items() if k!=file))
    write(D/'grading.diff',diff(O/file,N/file))
    L.mkdir()
    diffs=''
    for name in ('pool_bnd.sh','ready7.py'):
        p=L/name
        write(p,(A/name).read_text().replace(str(A),str(L)).replace(str(O.parent)+'/$bn_pin',str(N.parent)+'/$bn_pin').replace(str(O),str(N)).replace(O.name,N.name))
        assert O.name not in p.read_text() and N.name in p.read_text()
        p.chmod(0o555 if name.endswith('sh') else 0o444)
        diffs+=diff(A/name,p)
    orig=H.parent/'wr2_special_a2r1_20261229'
    short=H.parent/'g2'
    short.mkdir(mode=0o700)
    (short/'tmp').mkdir(mode=0o700)
    pins=json.loads((orig/'pins.json').read_text())
    assert sha(orig/'pins.json')==(orig/'ops/seal.sha').read_text().strip()
    transferred={}
    identical=[]
    for name,val in pins.items():
        src=P(name)
        assert sha(src)==val and not src.is_symlink(),name
        dst=src
        if src.is_relative_to(orig):
            dst=short/src.relative_to(orig)
            dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            if src==orig/'prepare.py':
                s=src.read_text().replace(str(A/'ready7.py'),str(L/'ready7.py')).replace(str(O),str(N))
                write(dst,s)
                write(D/'trainer.diff',diff(src,dst))
            else:
                shutil.copyfile(src,dst)
                assert sha(dst)==val
                identical.append(f"{val}  {dst.relative_to(short)}\n")
            dst.chmod(0o400)
        elif src==A/'ready7.py':dst=L/'ready7.py'
        elif src.is_relative_to(O):
            dst=N/src.relative_to(O)
            assert sha(dst)==val
        transferred[str(dst)]=sha(dst)
    assert len(transferred)==len(pins)
    write(D/'trainer-unchanged.sha256',''.join(sorted(identical)))
    write(short/'pins.json',json.dumps(transferred,indent=2,sort_keys=True)+'\n')
    write(short/'ops/seal.sha',sha(short/'pins.json')+'\n')
    for p in ['pins.json','ops/seal.sha']:(short/p).chmod(0o400)
    for p in ['first_verified.json','activated.json','recovery_attempts.json','runnable_first10.json','slot_metrics_7600.json']:
        shutil.copyfile(orig/'ops'/p,short/'ops'/p)
    for p in ['ops/controller.lock','ops/recovery.lock','ops/slot_report.lock','ops/writer.lock','handoff.lock']:
        write(short/p,'')
    assert len(json.loads((short/'ops/recovery_attempts.json').read_text()))==2
    assert len(os.fsencode(str(short/'tmp'/('x'*36))))<107
    print('trainer',short,sha(short/'pins.json'),len(identical),'identical',len(transferred),'pinned')
    for src,dst in ((B,b),(I,i)):
        dst.mkdir(mode=0o700)
        files=[]
        for line in (src/'SHA256SUMS').read_text().splitlines():
            val,name=line.split()
            assert sha(src/name)==val and P(name).name==name
            s=(src/name).read_text().replace(str(O),str(N)).replace(str(A),str(L))
            s=s.replace(orig.name,short.name).replace(sha(orig/'pins.json'),sha(short/'pins.json'))
            if name=='branch.json':
                for f in ('pool_bnd.sh','ready7.py'):s=s.replace(sha(A/f),sha(L/f))
            if name=='recover.py':s=s.replace(sha(B/'branch.json'),sha(b/'branch.json'))
            write(dst/name,s)
            files.append(f'{sha(dst/name)}  {name}\n')
            diffs+=diff(src/name,dst/name)
        write(dst/'SHA256SUMS',''.join(files))
    write(D/'helpers.diff',diffs)
    cron=subprocess.check_output(['crontab','-l'],text=True)
    lines=[t for t in cron.splitlines() if B.name in t or I.name in t]
    assert sum(l.startswith('@reboot') for l in lines)==2
    before='\n'.join(lines)+'\n'
    write(D/'cron.before',before)
    write(D/'cron.after',before.replace(B.name,b.name).replace(I.name,i.name))
    write(D/'plan.json',json.dumps(dict(old=str(O),new=str(N),deploy=str(L),original=str(A),boot=str(b),idle=str(i),boot_old=str(B),idle_old=str(I)),indent=2)+'\n')
    print('Old',O.name,'new',N.name,'unchanged',len(old)-1,'changed',file)
