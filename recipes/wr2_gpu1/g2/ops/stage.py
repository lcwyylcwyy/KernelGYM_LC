from pathlib import Path
import hashlib,os,shutil,json,time
old=Path('/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_after6950')/'checkpoints'
meta=json.loads((old/'bn_verified/7000.json').read_bytes())
src=old/'milestone_checkpoints/global_step_7000'
assert str(src)==meta['hdd'] and meta['full_hash']=='complete' and len(meta['sha256'])==12
hdd=old.parent.with_name('wr2_from7000_r3')
ssd=Path('/home/lingc1/training_runs/cufix_nvme/wr2_from7000_r3')
assert not hdd.exists() and not ssd.exists()
assert shutil.disk_usage(ssd.parent).free>110*2**30 and shutil.disk_usage(hdd.parent).free>150*2**30
hdd.mkdir(mode=0o700)
ssd.mkdir(mode=0o700)
dst=ssd/'milestones'/src.name
start=time.time()
for name,digest in meta['sha256'].items():
    p=src/name
    assert p.resolve()==p and p.is_file()
    out=dst/name
    out.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    with p.open('rb') as f,out.open('xb') as g:
        while b:=f.read(4*1024**2):
            h.update(b);g.write(b)
        g.flush();os.fsync(g.fileno())
    assert h.hexdigest()==digest
    with out.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    print(name,digest,round(time.time()-start,2),flush=True)
print('PASS',len(meta['sha256']))
