"""Paused lineage A entry. No network or write for check. Never start the previous trainer."""
import base64, contextlib, fcntl, json, math, os, re, shutil, time, uuid
import hashlib, zipfile
from pathlib import Path
from paths import sha, readj, atomic, stepname, MODEL, OPT, EXTRA, QUEUE

REASON = 'User requested manual pause of GPU1 correctness training; resume only on user request'
STOP = 'stop_after_save.json'
FILES = (MODEL, OPT, EXTRA, QUEUE, 'data.pt')
CONFIG = {'actor/fsdp_config.json'} | {'actor/huggingface/'+s for s in
    ('chat_template.jinja','config.json','generation_config.json','tokenizer.json','tokenizer_config.json')}
ALL = set(FILES) | CONFIG | {'.ssd_written'}
ROTATE = ('driver_started.json','train.log','archive.log','chunk_screen.log','heartbeat.json',STOP)
OLDPIN = '9c8d387d3652fce33ba99db19106374a96ede08e06ca99aeb08bacb772f54e5c'
G = 1 << 30

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def regular(p):
    require(p.is_file() and not p.is_symlink(), 'not a regular file: '+str(p))
    return p

def unique(pairs):
    d = dict(pairs)
    require(len(d)==len(pairs), 'duplicate JSON field')
    return d

def locked(p):
    # Observation must not create locks or interfere with a real owner.
    if not p.exists():
        require(not p.is_symlink(), 'broken link '+str(p))
        return False
    st=regular(p).stat()
    key='%02x:%02x:%d'%(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)
    return any(len(z)>5 and z[1]=='FLOCK' and z[5]==key for z in
               (line.split() for line in Path('/proc/locks').read_text().splitlines()))

def proc(pid):
    path=Path('/proc',str(pid))
    try:
        line=(path/'cmdline').read_bytes().replace(b'\0',b' ')
        require(line, 'empty process identity '+str(pid))
        return (path/'cwd').resolve(strict=True),line
    except (FileNotFoundError,ProcessLookupError):
        require(not path.exists(), 'ambiguous process '+str(pid))
        return None

def matches_process(info,roots):
    if info is None:return False
    cwd,args=info
    return (any(cwd.is_relative_to(p) or os.fsencode(p) in args for p in roots)
            or any(k in args for k in (b'run_ppo',b'segment_r2.sh',b'kernel.main_kernel')))

def check_pool():
    from prepare import POOL,GPU
    w=Path('/home/lingc1/training_runs/rl_profiler_split_20261124')/('correct_'+POOL)/'workers.tsv'
    workers=[int(t[1]) for t in (l.split() for l in w.read_text().splitlines()) if t[2]==GPU]
    require(len(set(workers))==len(workers)==10,'missing GPU1 pool workers')
    for pid in workers:
        info=proc(pid)
        require(info and (POOL.encode() in info[1] or b'worker' in info[1]),'missing or reused pool PID '+str(pid))
    require(any(line.split()[1].endswith(':%04X'%18277) and line.split()[3]=='0A'
                for name in ('tcp','tcp6') for line in Path('/proc/net',name).read_text().splitlines()[1:]),
            'no listener on 18277')
    return 'listener and worker PIDs only; no requests'

def check_gpu():
    # Disabled during offline preparation; never infer availability from a missing reading.
    require(os.environ.get('WR2_CHECK_NVML')=='1','unmeasured (CPU only); need 80000 MiB and allowed GPU1 owners')
    from recover_r2 import available
    require(available(),'GPU1 <80000 MiB or unexpected owner')

class Plan:
    def __init__(self,s,base,old,r,n,anchor,watch,obs):
        self.s,self.base,self.old,self.r,self.n,self.anchor,self.watch,self.obs=s,base,old,r,n,anchor,watch,obs
        self.ops=base/'ops'
        self.c=r/'checkpoints'
        self.cp=self.c/stepname(s)
        self.record=self.c/'bn_verified'/f'{s}.json'
        self.observed=base.parent/'small_probe/special_a2_20261229'/f'state_{s}/observed.json'
        self.bound=None
        self.tx=self.ops/'paused_transaction.json'
        self.oldledger=old/'ops/recovery_attempts.json'
        self.ledger=self.ops/'recovery_attempts.json'
        self.proof=None
        self.calls=0

    def permit(self,doc):
        h=sha(self.base/'pins.json')
        want=dict(order='GO SPECIAL start-paused',step=self.s,old=OLDPIN,new=h)
        meta=self.identity()
        if meta['sha256']=={} and meta.get('full_hash')=='not_requested':
            want['observed']=sha(regular(self.observed))
        require(doc==want and type(doc['step']) is int,'wrong approval: order, step, pins or observed')
        require(self.bound is None or self.bound==want,'approval changed during checks')
        require(sha(self.old/'pins.json')==OLDPIN and (self.ops/'seal.sha').read_text().strip()==h,'seal mismatch')
        self.bound=want

    def pause(self):
        raw=regular(self.r/STOP).read_bytes()
        d=json.loads(raw,object_pairs_hook=unique)
        driver=json.loads(regular(self.r/'driver_started.json').read_bytes(),object_pairs_hook=unique)
        require(set(driver)=={'owner','pid'} and len(set(driver.values()))==2
                and all(type(v) is int and v>1 for v in driver.values()),'invalid recorded driver')
        require(set(d)=={'time','step','reason','driver'} and type(d['step']) is int and d['step']==self.s
                and d['reason']==REASON and driver==d['driver'] and all(type(v) is int for v in d['driver'].values())
                and type(d['time']) in (int,float) and math.isfinite(d['time']) and d['time']>0,'not the user pause')
        return raw

    def check_pid(self,k):
        pid=readj(self.r/'driver_started.json')[k]
        require(type(pid) is int and pid>1,'invalid pid')
        info=proc(pid)
        require(not matches_process(info,(self.r,self.old,self.base)),f'{pid} active or ambiguous')
        return f'{pid} '+('reused by unrelated process' if info else 'gone')

    def no_driver(self):
        for p in Path('/proc').glob('[0-9]*'):
            try:
                if p.stat().st_uid!=os.getuid():continue
                cmd=(p/'cmdline').read_bytes().split(b'\0')
                if not any(b'run_ppo(' in arg or arg.endswith(b'segment_r2.sh') for arg in cmd):continue
                if not re.search(rb'(python|bash)',cmd[0]):continue
                roots=(self.r,self.base,self.old)
                require(not any((p/'cwd').resolve().is_relative_to(q) or any(os.fsencode(q) in a for a in cmd)
                                for q in roots),'live WR2 process '+p.name)
            except (FileNotFoundError,ProcessLookupError):continue

    def markers(self):
        return [self.c/'bn_verified/LATEST',self.c/'latest_checkpointed_iteration.txt',self.r/'bridge_archive_ready']

    def future(self):
        k=str(self.s+1)
        for p in (self.n,self.c,self.r):
            for root,dirs,files in os.walk(p,followlinks=False,onerror=lambda e: (_ for _ in ()).throw(e)):
                here=Path(root)
                for name in dirs+files:
                    child=here/name
                    if not re.search(r'(?<!\d)'+k+r'(?!\d)',str(child.relative_to(p))):continue
                    if child.is_symlink():
                        require(child==self.c/stepname(self.s+1) and child.resolve(strict=True)==self.n/stepname(self.s+1),
                                'unexpected link '+str(child))
                    require(child.is_dir(),'future artifact '+str(child))

    def identity(self):
        meta=readj(regular(self.record))
        require(meta['step']==self.s and set(meta['sizes'])==set(FILES),'wrong checkpoint record')
        require(self.cp.resolve(strict=True)==self.n/stepname(self.s),'wrong SSD target')
        mark=readj(regular(self.cp/'.ssd_written'))
        require(mark['step']==self.s and mark['time']==meta['written'],'SSD marker mismatch')
        return meta

    def tree(self):
        result={}
        for p in self.cp.rglob('*'):
            require(not p.is_symlink(),'nested link '+str(p))
            if not p.is_dir() and p.name!='.archive_complete':
                result[str(p.relative_to(self.cp))]=regular(p)
        return result

    def sizes(self):
        m=self.identity()
        for name in FILES:
            require(regular(self.cp/name).stat().st_size==m['sizes'][name]>0,'bad size '+name)
        require(sum(p.stat().st_size for p in self.tree().values())==m['size'],'size sum mismatch')

    def crc(self,path):
        with zipfile.ZipFile(path) as z:
            entries=z.infolist()
            require(entries and len({e.filename for e in entries})==len(entries),'empty or duplicate ZIP entries '+path.name)
            require(any(e.file_size for e in entries),'empty archive '+path.name)
            for e in entries:
                require(not e.file_size or e.CRC!=0,'zero CRC on nonempty '+e.filename)
                # Drain each entry, including metadata. No pickle or tensor loading.
                with z.open(e) as stream:
                    while stream.read(4<<20):pass
            return len(entries)

    def milestone(self):
        for n in range((self.s-1)//50*50,0,-50):
            f=self.record.with_name(f'{n}.json')
            if not os.path.lexists(f):continue
            d=json.loads(regular(f).read_bytes(),object_pairs_hook=unique)
            if d.get('full_hash')!='complete':continue
            require(d['step']==n and set(d['sha256'])==ALL and all(
                re.fullmatch('[0-9a-f]{64}',v) for v in d['sha256'].values()),'bad milestone manifest')
            return n,d['sha256']
        raise ValueError('no prior complete milestone')

    def hashes(self):
        m=self.identity()
        expected=m['sha256']
        files=self.tree()
        def stamp():
            info={k:p.stat() for k,p in self.tree().items()}
            return {k:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for k,s in info.items()}
        start=stamp()
        rule='saved SHA-256'
        if expected=={} and m.get('full_hash')=='not_requested':
            require(self.s%50 and set(files)==ALL,'wrong file set or missing milestone hashes')
            self.sizes()
            raw=regular(self.observed).read_bytes()
            h=hashlib.sha256(raw).hexdigest()
            require(self.bound is None or self.bound.get('observed')==h,'unapproved observation')
            obs=json.loads(raw,object_pairs_hook=unique)
            require(obs['step']==self.s and obs['record_sha']==sha(self.record),'observation not for this record')
            require(obs['sizes']=={k:p.stat().st_size for k,p in files.items()},'observed sizes mismatch')
            expected=obs['sha256']
            require(set(expected)==ALL,'incomplete observation')
            n,pins=self.milestone()
            for name in sorted(CONFIG):
                require(sha(files[name])==pins[name],'milestone SHA-256 mismatch '+name)
            entries={name:self.crc(files[name]) for name in FILES}
            rule=f'CRC {entries}, config=6/6 vs {n}, observed={h}'
        else:
            require(isinstance(expected,dict) and expected and set(expected)==set(files) and set(FILES)<=set(files),
                    'missing or partial saved SHA-256; full_hash='+str(m.get('full_hash')))
            require(self.bound is None or 'observed' not in self.bound,'hash rule changed')
        for name in files:
            require(sha(regular(self.cp/name))==expected[name],'SHA-256 mismatch '+name)
        require(m==self.identity() and start==stamp(),'manifest or files changed')
        if not m['sha256']:
            require(sha(self.observed)==h and sha(self.record)==obs['record_sha'] and
                    self.milestone()==(n,pins),'audit inputs changed')
        return f'{rule}; {len(files)}/{len(files)}'

    def history(self):
        h=readj(regular(self.oldledger))
        require(1<=len(h)<3 and h[0]['step']==7561 and h[0]['reason']=='trainer CUDA OOM'
                and [v['step'] for v in h]==sorted(set(v['step'] for v in h)) and h[-1]['step']<self.s,
                'wrong, reset or exhausted recovery ledger')
        return h

    def migration(self):
        from special_replay import check_copy
        from resume_r2 import checkpoint
        self.proof=check_copy(self.cp,self.s,legacy_only=True)
        checkpoint(self.s)
        return f"rows={self.proof['rows']} steps={self.proof['steps']}"

    def locks(self):
        for d in (self.old,self.base):
            for lock in ('controller','recovery','writer','slot_report'):yield d/'ops'/(lock+'.lock')
            yield d/'handoff.lock'
        yield self.c/'.archive.lock'
        yield self.c/'.bn_hdd_agent.lock'
        yield self.anchor.parent/'q35_cufix4000_gpu1offload.lock'
        yield self.obs/'measure/generation.lock'

    def sealed(self):
        from seal_r2 import validate
        from prepare import D,R,N,LINEAGE,TARGET,S
        require(__debug__ and (D,R,N,LINEAGE)==(self.base,self.r,self.n,'A') and S<=self.s<TARGET-1
                and self.s%50 and not (self.base/'TEST_ONLY').exists(),'bad invocation or test branch')
        require(os.environ.get('WR2_SMALL_SPECIAL') is None and os.environ.get('WR2_RUNNABLE')=='1','unsafe slot flags')
        require(sha(self.old/'pins.json')==OLDPIN,'old pins mismatch')
        validate()

    def gate(self,emit=print,gpu=check_gpu,pool=check_pool):
        bad=[]
        def test(name,fn):
            try:
                detail=fn()
                if detail is False:raise ValueError('condition false')
                emit('OK '+name+(' '+detail if isinstance(detail,str) else ''))
            except Exception as e:
                bad.append(name)
                emit('REFUSED '+name+': '+(str(e) or type(e).__name__))
        test('pins/config',self.sealed)
        for p in self.markers():
            test(p.name,lambda:require(int(regular(p).read_text())==self.s,'expected '+str(self.s)))
        test('ssd marker',self.identity)
        test('five sizes',self.sizes)
        test('all hashes',self.hashes)
        test('pause identity',self.pause)
        def log():
            with regular(self.r/'train.log').open('rb') as f:
                f.seek(max(0,f.seek(0,2)-4194304))
                require(re.search(rb'WR2 stop at verified step '+str(self.s).encode()+rb'(?!\d)',f.read()),'no exact stop log')
        test('verified stop log',log)
        for k in ('pid','owner'):test(k,lambda:self.check_pid(k))
        test('no active driver',self.no_driver)
        for p in self.locks():test(str(p),lambda:require(not locked(p),'lock busy; do not kill owner'))
        for name in ('evaluation.lock','constants.lock'):
            test(name,lambda:require(locked(self.obs/name),'observer absent; manual start required'))
        test('no S+1 file',self.future)
        test('no writer error',lambda:require(not os.path.lexists(self.r/'ssd_writer_error.txt'),'writer error present'))
        test('old watchdog paused',lambda:regular(self.watch))
        test('old anchor',lambda:require(int((self.anchor/'checkpoints/latest_checkpointed_iteration.txt').read_text())==7489,'old anchor moved'))
        test('ledger',self.history)
        for f in (self.tx,self.ledger,*(self.ops/k for k in ('first_verified.json','intent.json','activated.json','fallback.json','state.json'))):
            test('unused '+f.name,lambda:require(not os.path.lexists(f),'existing state '+str(f)))
        for p,need in [(self.n,65),(self.r,100),(Path('/dev/shm'),4)]:
            def disk():
                free=shutil.disk_usage(p).free
                require(free>=need*G if need==4 else free>need*G,f'{free/G:.2f} GiB, need {need}')
                return f'{free/G:.1f} GiB'
            test(str(p),disk)
        test('pool',pool)
        test('GPU1',gpu)
        if any(k in bad for k in ('five sizes','pins/config','all hashes')):
            test('migration',lambda:require(False,'unsafe to read state'))
        else:test('migration',self.migration)
        return bad

    def committed(self):
        return (any(int(p.read_text())>self.s for p in self.markers()) or
                (self.c/'bn_verified'/f'{self.s+1}.json').exists() or
                any((root/stepname(self.s+1)/'.ssd_written').exists() for root in
                    (self.c,self.n,self.n/'milestones',self.c/'milestone_checkpoints')) or
                (self.ops/'first_verified.json').exists())

    def sync(self,p):
        fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

    def move(self,src,dst):
        require(not os.path.lexists(dst),'archive conflict '+str(dst))
        src.rename(dst)
        self.sync(dst.parent)
        self.sync(src.parent)

    def rollback(self):
        tx=readj(regular(self.tx))
        require(tx['step']==self.s and tx['pin']==sha(self.base/'pins.json'),'transaction mismatch')
        require(not self.committed(),'new state saved: NO old-tree restore, manual 7550 fallback only')
        require(all(int(p.read_text())==self.s for p in self.markers()),'inspect inconsistent progress')
        self.no_driver()
        writers=[p for p in self.locks() if p.name in ('writer.lock','.archive.lock','.bn_hdd_agent.lock')]
        deadline=time.monotonic()+120
        while True:
            held=[p for p in writers if locked(p)]
            if not held:break
            left=deadline-time.monotonic()
            require(left>0,'writer/copier busy after 120 s: '+str(held))
            time.sleep(min(1.,left))
        require(not self.committed(),'new state saved: NO old-tree restore, manual 7550 fallback only')
        require(all(int(p.read_text())==self.s for p in self.markers()),'progress changed while draining')
        self.no_driver()
        for p in self.locks():
            if p not in (self.ops/'controller.lock',self.ops/'recovery.lock',self.obs/'measure/generation.lock'):
                require(not locked(p),'live owner; do not race '+str(p))
        folder=self.r/'segments'/tx['folder']
        require(folder.parent==self.r/'segments' and folder.name.startswith(f'step{self.s}_'),'unsafe archive')
        # Original files stay archived, including a byte-for-byte copy of the pause.
        for name in reversed(ROTATE):
            saved,cur=folder/name,self.r/name
            if saved.exists():
                if cur.exists() and os.path.samefile(saved,cur):continue
                if cur.exists():
                    if name==STOP:raise ValueError('a different stop exists; manual reconciliation required')
                    self.move(cur,folder/('failed_'+name))
                os.link(regular(saved),cur)
                self.sync(self.r)
        require(self.pause()==base64.b64decode(tx['pause']),'pause bytes differ')
        for name in ('intent.json','recovery_attempts.json','activated.json','state.json'):
            p=self.ops/name
            if p.exists():self.move(p,self.ops/(tx['folder']+'.failed.'+name))
        self.move(self.tx,self.ops/(tx['folder']+'.paused.json'))

    def begin(self,launch,report,note):
        raw=self.pause()
        stamp=f'step{self.s}_{time.time_ns()}'
        folder=self.r/'segments'/stamp
        h=self.history()
        atomic(self.tx,dict(step=self.s,pin=sha(self.base/'pins.json'),folder=stamp,
                            pause=base64.b64encode(raw).decode()))
        def rotate():
            require(self.pause()==raw and h==self.history(),'pause or ledger changed')
            self.future()
            folder.mkdir(parents=True,exist_ok=False)
            self.sync(folder.parent)
            for name in ROTATE:
                src=self.r/name
                if src.exists():self.move(src,folder/name)
            require((folder/STOP).read_bytes()==raw,'pause archive changed')
            return folder
        try:
            atomic(self.ledger,self.oldledger.read_text())
            require(readj(self.ledger)==h,'recovery ledger mismatch')
            atomic(self.ops/'intent.json',raw.decode())
            atomic(self.ops/'activated.json',dict(time=time.time(),intent=json.loads(raw),
                   start=self.s,lineage='A',proof=self.proof))
            (self.ops/'writer.lock').touch(exist_ok=True)
            (self.base/'handoff.lock').touch(exist_ok=True)
            note('special paused handoff',step=self.s)
            end=launch(self.s,None,rotation=rotate,first_commit=report)
            require(end>self.s and self.committed(),'no new save')
            return end
        except BaseException:
            if not self.committed():self.rollback()
            raise

def report_after_commit():
    import subprocess
    from paths import D
    subprocess.run(['screen','-L','-Logfile',str(D/'slot_report.log'),'-dmS','wr2_special_a2_report',
                    'bash',D/'cpu.sh',D/'ops/report_slot.py','watch'],cwd=D,check=True,
                   env={k:v for k,v in os.environ.items() if k!='STY'})

def current(s):
    from prepare import D,R,N,OLD_RUN
    return Plan(s,D,D.parent/'wr2_from7000_r3',R,N,OLD_RUN,
                Path.home()/'.local/state/drkernel-gpu1-watchdog/paused',D.parent/'wr2_segments')

def enter(mode,s):
    from recover_r2 import launch,exclusive,note,follow_owner,TARGET,verified,cause
    require(__debug__,'-O disabled')
    p=current(s)
    if mode=='check':
        raise SystemExit(2 if p.gate() else 0)
    require(mode=='start-paused','bad command')
    def approved():
        doc=json.loads(regular(p.ops/f'approval-start-paused-{s}.json').read_bytes(),object_pairs_hook=unique)
        p.permit(doc)
    approved()
    require(not (p.base/'TEST_ONLY').exists(),'test copy')
    # Directory lock serializes recovery even if a SIGKILL preceded the first lock file.
    fd=os.open(p.ops,os.O_DIRECTORY|os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if p.tx.exists():
            require(not locked(p.ops/'controller.lock') and not locked(p.ops/'recovery.lock'),'active owner')
            p.rollback()
            raise SystemExit('restored pause only; review before any new attempt')
        require(not p.gate(),'preconditions refused; nothing started')
        approved()
        with exclusive(p.ops/'recovery.lock'):
            with exclusive(p.ops/'controller.lock'):
                try:
                    end=p.begin(launch,report_after_commit,note)
                    if end==TARGET:
                        note('training complete',step=end)
                        return
                except Exception:
                    if not p.committed() or verified()<=s or not cause(p.r,verified()):raise
            follow_owner()
    finally:os.close(fd)
