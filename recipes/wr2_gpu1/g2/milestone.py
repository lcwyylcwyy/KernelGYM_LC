"""Publish x50 archives. SSD and HDD publication are independent commits."""
from ssd_store import *

def copy_verified(src,dst):
    digest=hashlib.sha256()
    if dst.exists():
        assert dst.is_file() and not dst.is_symlink() and dst.stat().st_nlink==1
    with src.open('rb') as inp,dst.open('wb') as out:
        for block in iter(lambda:inp.read(4*2**20),b''):
            digest.update(block)
            out.write(block)
        out.flush()
        os.fsync(out.fileno())
    expected=digest.hexdigest()
    if dst.stat().st_size!=src.stat().st_size or sha(dst)!=expected:
        raise OSError('copy hash/size mismatch: '+str(dst))
    return expected

def done(db,s):
    path=db.m/stepname(s)
    assert path.resolve()==path
    mark=path/'.archive_complete'
    if not mark.exists():return False
    meta=readj(db.rec(s))
    assert mark.is_file() and not mark.is_symlink() and int(mark.read_text())==s
    assert meta['step']==s and meta.get('hdd')==str(path) and meta['full_hash']=='complete'
    tree=files(path)
    assert tree.keys()==meta['sha256'].keys()
    assert all(tree[k].stat().st_size==meta['sizes'][k] for k in FILES)
    return True

def archive(db,s):
    assert s%50==0 and s>db.base and s<=min(available(db.c),int((db.v/'LATEST').read_text()))
    name=stepname(s)
    with (db.c/f'.bn_hdd_{s}.lock').open('a') as guard,pin(s,db.c) as public:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if done(db,s):return
        start=time.time()
        src=db.bank/name
        dst=db.m/name
        assert src.resolve()==src==public.resolve() and src.is_dir()
        assert db.m.resolve()==db.m and dst.resolve()==dst
        rec=readj(db.rec(s))
        assert rec['step']==s and rec['ssd'] and int(readj(src/'.ssd_written')['step'])==s
        tree=files(src)
        assert all(tree[k].stat().st_size==rec['sizes'][k] for k in FILES)
        if not dst.exists():
            # Retry only in our own unpublished directory; never overwrite a milestone.
            tmp=db.m/('.partial-running-'+name)
            tmp.mkdir(exist_ok=True,mode=0o700)
            assert tmp.resolve()==tmp and set(files(tmp))<=set(tree)
            assert not os.path.lexists(tmp/'.archive_complete')
            hashes={}
            for k,p in sorted(tree.items()):
                out=tmp/k
                out.parent.mkdir(parents=True,exist_ok=True)
                assert out.parent.resolve()==out.parent
                hashes[k]=copy_verified(p,out)
            assert files(tmp).keys()==tree.keys()
            for folder,_,_ in os.walk(tmp,topdown=False):sync(folder)
            assert not os.path.lexists(dst)
            tmp.rename(dst)
            sync(db.m)
        else:
            # Interruption between rename, receipt and marker. Recheck both copies.
            hashes={k:sha(p) for k,p in tree.items()}
            assert {k:sha(p) for k,p in files(dst).items() if not k.startswith('.archive_complete.')}==hashes
        rec.update(sha256=hashes,full_hash='complete',hdd=str(dst),sealed=time.time(),
                   copy_seconds=round(time.time()-start,3))
        atomic(db.rec(s),rec)
        # The marker is written last. Stage it outside the archive to keep its file set exact.
        marker=db.m/('.ready-running-'+name)
        atomic(marker,str(s)+'\n')
        marker.replace(dst/'.archive_complete')
        sync(dst);sync(db.m)
        assert done(db,s)
        db.log(s,'hdd_verified',seconds=rec['copy_seconds'],archive=str(dst))

def retire(db,s):
    assert s%50==0 and s>db.base
    if s>=min(available(db.c),int((db.v/'LATEST').read_text())):return False
    try:
        with pin(s,db.c,exclusive=True,blocking=False) as public:
            src=db.bank/stepname(s)
            dst=db.m/stepname(s)
            assert src.resolve()==src and done(db,s)
            assert public.is_symlink() and public.readlink() in (src,dst)
            link(dst,public)
            assert public.resolve()==dst and available(db.c)>s
            if src.exists():
                shutil.rmtree(src)
                sync(db.bank)
                db.log(s,'ssd_replica_retired',archive=str(dst))
            return True
    except BlockingIOError:return False

def backlog(db):
    latest=min(available(db.c),int((db.v/'LATEST').read_text()))
    return sorted(s for p in db.bank.glob('global_step_*') if db.base<(s:=int(p.name.split('_')[-1]))<=latest and s%50==0)

if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.nice(0)>=10
    archive(Store(C,N,readj(D/'cut.json')['step']),int(sys.argv[1]))
