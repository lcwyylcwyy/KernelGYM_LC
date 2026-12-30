"""Single writer in the BN run. The public tracker is not a write-completion signal."""
from paths import *
import fcntl, shutil, subprocess, zipfile, torch
from contextlib import contextmanager
FILES=(MODEL,OPT,EXTRA,'data.pt',QUEUE)
def sync(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def link(src,dst):
    assert src.is_absolute()
    if os.path.lexists(dst):
        assert dst.is_symlink()
        if dst.readlink()==src:return
    temp=dst.with_name('.link-'+dst.name+'-'+str(os.getpid())+'-'+str(time.time_ns()))
    temp.symlink_to(src,target_is_directory=True)
    os.replace(temp,dst)
    sync(dst.parent)
@contextmanager
def pin(s,c=C,exclusive=False,blocking=True):
    folder=c/'.bn_pins'
    folder.mkdir(exist_ok=True)
    with (folder/f'{s}.lock').open('a') as f:
        flags=fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(f,flags if blocking else flags|fcntl.LOCK_NB)
        yield c/stepname(s)
def available(c):
    return int((c/'latest_checkpointed_iteration.txt').read_text())
def files(p):
    tree={}
    for path in p.rglob('*'):
        assert not path.is_symlink()
        if path.is_file() and path.name!='.archive_complete':
            tree[str(path.relative_to(p))]=path
    return tree
def light(p,s,previous,real):
    assert p.name==stepname(s) and p.resolve()==p
    meta=readj(p/'.ssd_written')
    assert meta['step']==s
    sizes={}
    tree=files(p)
    for f in FILES:
        sizes[f]=tree[f].stat().st_size
        assert sizes[f]>0
        with zipfile.ZipFile(tree[f]) as z:
            assert z.infolist() and any(x.filename.endswith('/data.pkl') for x in z.infolist())
            assert sum(x.file_size for x in z.infolist())<=sizes[f]
        if f in (OPT,MODEL):
            assert sizes[f]==previous['sizes'][f] or abs(sizes[f]-previous['sizes'][f])<max(16,previous['sizes'][f]//1000)
            if real:assert sizes[f]>=(14 if f==OPT else 7)*G
        else:
            obj=torch.load(tree[f],weights_only=False,map_location='cpu')
            if f==EXTRA:
                assert obj['lr_scheduler']['last_epoch']==s and obj['rng']
                if real:assert all(x==3e-7 for x in obj['lr_scheduler']['_last_lr'])
            elif f==QUEUE:
                assert obj['global_step']==s
                assert all(k in obj for k in ['pending_fresh_batches','hard_batches'])
                if real:
                    from kernel.runnable_slot import check_saved
                    check_saved(obj['wr2_review'],s)
            else:
                assert 'bridge_v1' not in obj and 0 <= obj['_num_yielded'] <= 20321
    for path in tree.values():sync(path)
    for dirpath,_,_ in os.walk(p,topdown=False):sync(dirpath)
    sync(p.parent)
    return dict(step=s,sizes=sizes,size=sum(x.stat().st_size for x in tree.values()),ssd=True,
                written=meta['time'],ts=time.time(),sha256={},full_hash='pending' if not s%50 else 'not_requested')

class Store:
    def __init__(self,c,n,base,real=True):
        self.c,self.n,self.base,self.real=c,n,base,real
        self.m=c/'milestone_checkpoints';self.v=c/'bn_verified'
        self.bank=n/'milestones';self.ready=c.parent/'bridge_archive_ready'
        self.events=c.parent/'ssd_events.jsonl'
        for p in [self.m,self.v,self.bank]:p.mkdir(exist_ok=True)
        assert c.resolve()==c and n.resolve()==n
        assert not real or (n==N and c==C and base>=6600)
        assert self.bank.resolve()==self.bank and self.bank.stat().st_dev==n.stat().st_dev
    def log(self,s,label,**kw):
        with self.events.open('a') as f:
            f.write(json.dumps(dict(step=s,action=label,time=time.time(),**kw))+'\n')
    def rec(self,s):return self.v/f'{s}.json'
    def stage(self,s):
        name=stepname(s)
        dest=self.n/name
        dest.mkdir(exist_ok=True)
        assert dest.resolve()==dest
        if any(dest.iterdir()):
            assert s==available(self.c)+1 and (self.c/name).readlink()==dest
            assert not (dest/'.ssd_written').exists() and not self.rec(s).exists()
            with pin(s,self.c,exclusive=True,blocking=False):
                # Never overwrite an interrupted save in place.
                partial=self.n/f'.incomplete-{s}-{time.time_ns()}'
                dest.rename(partial);dest.mkdir()
                self.log(s,'partial_quarantined',location=str(partial))
        if os.path.lexists(self.c/name):assert (self.c/name).readlink()==dest
        else:link(dest,self.c/name)
        sync(self.n)
    def publish(self,s,after=None):
        assert available(self.c)==s-1
        name=stepname(s)
        p=self.n/name
        with pin(s,self.c,exclusive=True):
            if not s%50 and (self.bank/name).exists():
                assert not p.exists()
                p=self.bank/name
            else:assert (self.c/name).readlink()==p
            info=light(p,s,readj(self.rec(s-1)),self.real)
            if not s%50:
                if p.parent==self.n:
                    p.rename(self.bank/name)
                    sync(self.n);sync(self.bank)
                    p=self.bank/name
                # No HDD directory or commit marker until the copy has passed verification.
                link(p,self.c/name)
            atomic(self.rec(s),info)
            atomic(self.c/'latest_checkpointed_iteration.txt',str(s))
            atomic(self.v/'LATEST',str(s)+'\n')
        if after:after()
        return info
    def release(self,s,target):
        assert available(self.c)==s and readj(self.rec(s))['step']==s
        if s<target:self.stage(s+1)
        atomic(self.ready,str(s))
        info=readj(self.rec(s))
        lag=round(time.time()-info['written'],3) if 'written' in info else None
        self.log(s,'release',seconds=lag)
        print(time.ctime(),'ready',s,lag,flush=True)
    def reap(self):
        last=available(self.c)
        assert last==int((self.v/'LATEST').read_text()) and (self.c/stepname(last)/OPT).is_file()
        for p in self.n.glob('global_step_*'):
            s=int(p.name.split('_')[-1])
            if not self.base<=s<last or not s%50:continue
            try:
                with pin(s,self.c,exclusive=True,blocking=False):
                    public=self.c/p.name
                    assert p.resolve()==p and p.name==stepname(s)
                    assert available(self.c)>s and readj(self.rec(s))['step']==s
                    assert not (self.m/p.name).exists() and not (self.c/'model_only'/p.name).exists()
                    if os.path.lexists(public):
                        assert public.is_symlink() and public.readlink()==p
                        public.unlink();sync(self.c)
                    shutil.rmtree(p);sync(self.n)
                    self.log(s,'retired',successor=last)
            except BlockingIOError:continue
    def recover(self):
        s=available(self.c)
        assert s>=self.base
        rec=readj(self.rec(s))
        assert rec['step']==s
        current=self.c/stepname(s)
        assert all((current/name).stat().st_size==rec['sizes'][name] for name in FILES)
        if int((self.v/'LATEST').read_text())!=s:
            assert int((self.v/'LATEST').read_text())==s-1
            atomic(self.v/'LATEST',str(s)+'\n')
        self.reap()
        return s
def ensure_copier(store):
    # An independent screen can finish the last copy after the launcher exits.
    with (store.c/'.bn_hdd_agent.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
    try:
        subprocess.run(['screen','-dmS','wr2_r3_hdd_1226','bash',D/'cpu.sh','copier.py'],
                       check=True,cwd=D,timeout=5,env={k:v for k,v in os.environ.items() if k!='STY'})
    except Exception as exc:
        store.log(available(store.c),'copier_start_error',detail=str(exc))
        atomic(D/'archive_alert.md',f'[KNOWN] {time.ctime()} HDD 归档服务未启动，SSD 副本保留，自动重试：{exc}\n')

def supervise(owner):
    start=int(os.environ['BN_START']);target=int(os.environ['BN_TARGET'])
    assert os.getppid()==owner and start<target
    with (C/'.archive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        base=readj(D/'cut.json')['step']
        store=Store(C,N,base)
        last=store.recover()
        assert last==start
        atomic(D/'ssd_writer.json',dict(pid=os.getpid(),owner=owner,start=start,target=target,source=sha(D/'ssd_store.py')))
        store.release(last,target)
        next_check=next_agent=0
        while os.getppid()==owner:
            if last<target and any((p/stepname(last+1)/'.ssd_written').exists() for p in (N,store.bank)):
                last+=1
                store.publish(last)
                store.release(last,target)
                store.reap()
            if time.monotonic()>=next_check:
                store.reap()
                next_check=time.monotonic()+3
            if time.monotonic()>=next_agent:
                ensure_copier(store)
                next_agent=time.monotonic()+30
            time.sleep(.25)
if __name__=='__main__':
    try:
        supervise(int(sys.argv[1]))
    except BaseException:
        import traceback
        atomic(R/'ssd_writer_error.txt',time.ctime()+'\n'+traceback.format_exc())
        raise

