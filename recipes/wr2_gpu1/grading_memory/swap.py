"""WR2 R3 A / GPU1 only. Default: read-only. Execution needs a separately reviewed seal.
Use /usr/bin/python3 -IB swap.py --dry-run. Never send signals to a training PID.
"""
import argparse, ast, fcntl, hashlib, json, os, re, runpy, signal, subprocess as sp
import sys, time, traceback, tempfile
from pathlib import Path as P
from types import SimpleNamespace
if not __debug__: raise RuntimeError("assertions required")
HERE=P(__file__).resolve().parent
H=HERE.parent
BASE=H.parent
sys.path.insert(0,str(HERE))
from stage import sums,digest,sha
def read(p):return json.loads(p.read_bytes())
def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,indent=2)
        f.flush()
        os.fsync(f.fileno())
def require(ok,err):
    if not ok:raise RuntimeError(err)
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
plan={k:P(x) for k,x in read(HERE/'plan.json').items()}
def version(new):
    boot=plan['boot' if new else 'boot_old']
    idle=plan['idle' if new else 'idle_old']
    b=read(boot/'branch.json')
    deploy=plan['deploy' if new else 'original']
    return SimpleNamespace(new=new,boot=boot,idle=idle,config=b,deploy=deploy,trainer=P(b['sealed']),
         root=plan['new' if new else 'old'],helper=runpy.run_path(str(deploy/'ready7.py')))
OLD,NEW=version(False),version(True)
GPU='GPU-c3f56bd5-f39b-9469-eece-14dad2a09604'
RID='g1wd_261221_bnd'
POOL=OLD.helper['ROOT']/('correct_'+RID)
RUN=P(OLD.config['run'])
OBS=BASE/'wr2_segments'
OPS=OLD.trainer/'ops'
END=RUN/'stop_after_save.json'
LEDGER=OPS/'recovery_attempts.json'
APPROVAL=H/'approval-grading-memory-20261230.json'
PANEL=HERE/'check100.jsonl'
REAL=HERE/'real.jsonl'
DR='/home/lingc1/anaconda3/envs/drkernel-t34fix-vllm027-cu132/bin/python'
LOCK='wr2_7561_pool'
clock=time.monotonic
def until(end,fn):
    last='not ready'
    while clock()<end:
        try:
            value=fn()
            if value:return value
        except Exception as e:last=repr(e)
        time.sleep(1)
    raise TimeoutError(last)
def output(*cmd,timeout=6):
    return sp.check_output(cmd,text=True,timeout=timeout)
def paths_pin(v):
    vals={}
    for n in ast.parse((v.trainer/'prepare.py').read_text()).body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('READY','SNAP'):
            vals[n.targets[0].id]=P(ast.literal_eval(n.value.args[0]))
    return vals==dict(READY=v.deploy/'ready7.py',SNAP=v.root)
def checks(v):
    b=v.config
    assert b['lineage']=='A' and b['gpu']==GPU and b['pool_id']==RID and b['port']==18277 and b['workers']==10
    assert b['run']==str(RUN) and b['target']==10000
    assert v.helper['V3']==v.root and v.helper['GPU']==GPU
    assert digest(sums(v.root))==v.root.name
    assert not any(f.is_symlink() or os.access(f,os.W_OK) for f in [v.root,*v.root.rglob('*')])
    assert sha(v.root/'bn-training-v1.template')=='c40502516c70720e7eacd68d3517f1de6037ba48f2dab03763417de296557525'
    for name,value in b['assets'].items():assert sha(BASE/name)==value
    for root in (v.boot,v.idle):
        assert not (root/'paused').exists()
        for line in (root/'SHA256SUMS').read_text().splitlines():
            value,name=line.split()
            assert sha(root/name)==value
    assert str(v.root) in (v.idle/'watch.py').read_text()
    assert v.trainer.name in (v.idle/'watch.py').read_text()
    for path,value in read(v.trainer/'pins.json').items():assert sha(P(path))==value,path
    assert paths_pin(v)
    if v.new:assert len(bytes(v.trainer/'tmp'/('x'*36)))<107
    assert b['pins_sha256']==sha(v.trainer/'pins.json')==(v.trainer/'ops/seal.sha').read_text().strip()
    sp.run(['bash','-n',v.deploy/'pool_bnd.sh'],check=True,timeout=5)
    assert sha(PANEL)=='1297677a9c6e2ea5f1c1c4d4cb8ac1e212ae761980c4ee90040ef5d597f9b9d0'
    assert sha(BASE.parent/'bn_curriculum_pilot_20261220/harness/profile_turn1_offline.py')=='9e69a2d7b6153f37672a7bb39bdc07501f2a31e874091cb7bd3b046808134dab'
def authorized():
    meta=APPROVAL.lstat()
    assert APPROVAL.is_file() and not APPROVAL.is_symlink() and meta.st_uid==os.getuid() and not meta.st_mode&0o022
    doc=read(APPROVAL)
    assert doc['approved'] is True and doc['pool']==RID and doc['expires_unix']>time.time()
    assert doc['sha256']==sha(HERE/'SWAP.sha256') and doc['panel']==sha(PANEL)
    assert doc['real']==sha(REAL) and doc['trainer']==sha(NEW.trainer/'pins.json')
    for line in (HERE/'SWAP.sha256').read_text().splitlines():
        digest_,name=line.split('  ',1)
        assert sha(HERE/name)==digest_,name
    require(paths_pin(OLD) and paths_pin(NEW),'BLOCKED: a reviewed compatible training preflight is mandatory')
    assert all((v.trainer/'ops/recovery_attempts.json').read_bytes()==LEDGER.read_bytes() for v in (OLD,NEW))
    return doc
def marker():
    files=['checkpoints/latest_checkpointed_iteration.txt','checkpoints/bn_verified/LATEST','bridge_archive_ready']
    a,b,c=[int((RUN/f).read_text()) for f in files]
    assert a==b==c and 7598<=a<10000
    assert read(RUN/f'checkpoints/bn_verified/{a}.json')['step']==a==read(RUN/f'checkpoints/global_step_{a}/.ssd_written')['step']
    assert not (RUN/'ssd_writer_error.txt').exists()
    return a
def held(p):
    key=p.stat()
    dev='%02x:%02x:%d'%(os.major(key.st_dev),os.minor(key.st_dev),key.st_ino)
    return any(len(x)>5 and x[5]==dev for x in map(str.split,P('/proc/locks').read_text().splitlines()))
def unrelated_generator(argv,devices):
    # A different job uses a copy with the same basename. An unknown assignment
    # or a shared endpoint is not sufficient evidence to disregard the process.
    if any('18277' in a or str(BASE) in a or str(RUN) in a for a in argv):return False
    external='/home/lingc1/cc_speedup_20261221/'
    if not any(a.startswith(external) and a.endswith('/generate_native_cot_spawn_safe_20261009.py')
               for a in argv):return False
    if argv.count('--dataset')!=1:return False
    i=argv.index('--dataset')+1
    if i>=len(argv) or not argv[i].startswith(external) or '..' in P(argv[i]).parts:return False
    return devices!=GPU and bool(re.fullmatch(r'(GPU|MIG)-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',devices))
def observers(s):
    assert held(OBS/'evaluation.lock') and held(OBS/'constants.lock')
    assert not held(OBS/'measure/generation.lock')
    last=s//50*50
    require(last>=7650,'waiting for 7650 grading and join')
    for step in sorted({7650,last}):
        path=OBS/f'eval{step}'
        done=read(path/'grading_done.json')
        assert done['step']==step and done['joined']==sha(path/'joined.json')
    assert not any(int(x.name[4:])>last and not (x/'grading_done.json').exists()
                   for x in OBS.glob('eval[0-9]*') if x.name[4:].isdigit() and x.is_dir())
    for p in P('/proc').glob('[0-9]*/cmdline'):
        try:
            if p.stat().st_uid!=os.getuid():continue
            args=p.read_bytes().split(b'\0')
        except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        if any(x.endswith((b'profile_turn1_offline.py',b'generate_native_cot_spawn_safe_20261009.py',b'serial_eval.py',b'regrade.py')) for x in args):
            if any(x.endswith(b'generate_native_cot_spawn_safe_20261009.py') for x in args):
                try:
                    env=(p.parent/'environ').read_bytes().split(b'\0')
                except (FileNotFoundError,ProcessLookupError):continue
                visible=[os.fsdecode(x.split(b'=',1)[1]) for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES=')]
                if len(visible)==1 and unrelated_generator(list(map(os.fsdecode,args)),visible[0]):continue
            raise RuntimeError('grading or generation in progress: PID '+p.parent.name)
def quiet(v):
    h=v.helper
    end=clock()+8
    health=h['get']('health',end)
    q=h['get']('queue/status',end)
    prefix='rlsplit_correct_'+RID
    assert health['status']=='healthy' and health['active_tasks']==0
    assert set(q['pending_by_prefix'])<={prefix,prefix+'_legacy'} and prefix in q['pending_by_prefix']
    assert set(q['worker_queues'])<=h['worker_names'](RID)
    assert all(type(n) is int and n==0 for n in [q['pending'],*q['pending_by_prefix'].values(),*q['worker_queues'].values(),
           health['queue_status']['processing'],health['queue_status']['pending']])
def children(pid):
    return {int(i) for path in P('/proc',str(pid),'task').glob('*/children') for i in path.read_text().split()}
def args(pid):
    return [os.fsdecode(x) for x in P('/proc',str(pid),'cmdline').read_bytes().split(b'\0')[:-1]]
def identity(pid):
    root=P('/proc',str(pid))
    assert root.stat().st_uid==os.getuid()
    fields=(root/'stat').read_text().rsplit(')',1)[1].split()
    assert fields[0]!='Z'
    return dict(pid=pid,ppid=int(fields[1]),start=fields[19],cmd=args(pid))
def pid_signal(r):
    fd=os.pidfd_open(r['pid'])
    try:
        assert identity(r['pid'])==r
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally:os.close(fd)
def control(v):
    raw=output('screen','-ls')
    scr,=re.findall(r'(?m)^\s*(\d+)\.'+LOCK+r'\s',raw)
    pid,=children(int(scr))
    who=identity(pid)
    assert who['cmd']==['bash',str(v.deploy/'pool_bnd.sh'),'correct',RID]
    assert who['ppid']==int(scr)
    return who
def inventory(v,deadline):
    h=v.helper
    rows=h['pool_once'](RID,v.root,deadline)
    who=control(v)
    pid=who['pid']
    assert os.path.samefile(P('/proc',str(pid),'fd/9'),h['PORT_LOCK'])
    assert (P('/proc',str(pid),'cwd')).resolve()==v.root
    direct=children(pid)
    other=direct-set(map(int,rows.values()))
    assert len(direct)==12 and len(other)==2
    assert sum(b'kernelgym.server.api.server' in h['process'](p)[4] for p in other)==1
    assert sum(bytes(POOL/'controller.log') in h['process'](p)[4] for p in other)==1
    for p in direct:
        proc=h['process'](p)
        assert proc[0]==pid
        h['validate_env'](proc,v.root,RID)
    return dict(controller=who,direct=[identity(p) for p in sorted(direct)],rows=rows)
def idle_memory(v):
    quiet(v)
    rows=inventory(v,clock()+10)['rows']
    live={}
    for name,pid in rows.items():
        p,=[i for i in children(pid) if '--multiprocessing-fork' in args(i)]
        v.helper['validate_env'](v.helper['process'](p),v.root,RID)
        assert P('/proc',str(p),'wchan').read_text().strip() in ('anon_pipe_read','pipe_read')
        live[p]=int(pid)
    out=output('nvidia-smi','-i',GPU,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits')
    mib={int(l.split(',')[0]):int(l.split(',')[1]) for l in out.splitlines()}
    assert set(live)==set(mib) and len(live)==10
    assert all((mib[p]+1)*2**20<=2_000_000_000 and identity(p)['ppid']==parent for p,parent in live.items())
    v.helper['gpu'](clock()+10)
    return mib

def panel_pass(job,attempt):
    # Invoked only by a gated transaction. Independent task IDs; no inference.
    import panel
    kb=panel.kb
    rows=[json.loads(x) for x in PANEL.read_text().splitlines()]
    remaining=read(job/'diff1.json') if attempt==2 else {}
    qs=kb.records(panel.M/'turn1_generations.jsonl')
    diffs={}
    for mode in ('train','eval'):
        expected={(r['dataset_index'],r['sample']):r for r in rows if r['mode']==mode and
                 (attempt==1 or keytag(mode,r['dataset_index'],r['sample']) in remaining)}
        if not expected:continue
        items={k:qs[k] if mode=='train' else kb.eval_copy(qs[k]) for k in expected}
        for k,q in items.items():
            assert q['problem_id']==expected[k]['problem'] and q['sample_id']==expected[k]['sample']
            assert panel.digest(q['reference_code'])==expected[k]['reference_sha256']
            assert panel.digest(q['response'])==q['response_sha256']==expected[k]['response_sha256']
        loc=job/f'grade{attempt}_{mode}'
        loc.mkdir()
        src=loc/'generations.jsonl'
        dest=loc/'evaluations.jsonl'
        kb.write_records(src,items.values())
        cfg=kb.SETTINGS['profiler_plan']
        assert cfg['server']=='http://127.0.0.1:18277' and cfg['python']=='/home/lingc1/anaconda3/envs/qwen35-drkernel-sft-cu132/bin/python'
        kb.call([cfg['python'],'-B',panel.harness,'--generations',src,'--evaluations',dest,
          '--output-dir',loc/'artifacts','--server-url',cfg['server'],'--task-prefix',f'gm{job.name[-13:]}_{attempt}_{mode}',
          '--expected',len(items),'--concurrency',10,'--num-correct-trials',5,'--num-perf-trials',1,
          '--task-timeout',150,'--client-timeout',1200,'--max-retries',1,'--extraction-mode','protocol',
          '--reference-backend','torch_compile','--correctness-only','--detect-decoy','--force-refresh'],loc/'client.log')
        grades=kb.records(dest)
        result=panel.check_scores(items,grades,expected,loc/'scores.jsonl')
        for k,row in expected.items():
            new_error=grades[k]['evaluation'].get('error_code')
            if row['original_error']=='TIMEOUT_ERROR':
                save(loc/f'stored_timeout_{k[0]}_{k[1]}.json',dict(
                    before=row,after=grades[k],scores=result.get(k,row['expected'])))
            elif k in result or new_error=='TIMEOUT_ERROR':
                # A new timeout is a discrepancy even if the boolean scores coincide.
                diffs[keytag(mode,*k)]=result.get(k,dict(error_code=new_error))
    save(job/f'diff{attempt}.json',diffs)
def keytag(mode,pid,sample):return f'{mode}:{pid}:{sample}'

def grade(job,attempt,end,kind='panel'):
    require(clock()<end,'no remaining comparison window')
    assert kind in ('panel','real')
    with (job/f'{kind}{attempt}.log').open('x') as out:
        p=sp.Popen([DR,'-IB',__file__,'--internal',kind,str(job),str(attempt)],
                   stdout=out,stderr=sp.STDOUT,start_new_session=True,env=launch_env(job))
        try:
            if p.wait(timeout=max(.01,end-clock())):raise RuntimeError('panel failed')
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except sp.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait(timeout=5)
    prefix='real_' if kind=='real' else ''
    return read(job/f'{prefix}diff{attempt}.json')

def cron_switch(old):
    lines=output('crontab','-l').splitlines(True)
    before,after=[(HERE/('cron.'+k)).read_text().splitlines(True) for k in ('before','after')]
    if not old:before,after=after,before
    assert len(before)==len(after)==3 and all(lines.count(x)==1 and y not in lines for x,y in zip(before,after))
    return ''.join(lines),''.join(dict(zip(before,after)).get(x,x) for x in lines)
def cron_replace(a,b):
    assert output('crontab','-l')==a
    sp.run(['crontab','-'],input=b,text=True,timeout=10,check=True)
    assert output('crontab','-l')==b
def watcher(v):
    lines=output('screen','-ls')
    if '.idle_release' not in lines:return None
    screen,=re.findall(r'(?m)^\s*(\d+)\.idle_release\s',lines)
    pid,=children(int(screen))
    rec=identity(pid)
    assert rec['cmd']==['/usr/bin/python3','-Bu',str(v.idle/'watch.py'),'--execute','--watch']
    return rec
def change_watch(old,new):
    rec=watcher(old)
    if rec:
        pid_signal(rec)
        until(clock()+15,lambda:'.idle_release' not in output('screen','-ls'))
    sp.run(['screen','-dmS','idle_release','-L','-Logfile',new.idle/'watch.log',
            '/usr/bin/python3','-Bu',new.idle/'watch.py','--execute','--watch'],check=True,timeout=10)
    until(clock()+10,lambda:watcher(new))
def launch_env(job,owner=False):
    env=dict(HOME=str(P.home()),LOGNAME='lingc1',USER='lingc1',LANG='C.UTF-8',TERM='xterm',
          PATH='/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
          NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',CUDA_VISIBLE_DEVICES='',TMP=str(job),
          TEMP=str(job),TMPDIR=str(job),WR2_R3_LINEAGE='A',WR2_RUNNABLE='1')
    if owner:
        ipc=tempfile.mkdtemp(prefix='wrg_',dir=BASE.parent)
        assert len(bytes(P(ipc)/('x'*36)))<107
        env['VLLM_RPC_BASE_PATH']=ipc
    return env
def empty_key():
    return output('redis-cli','--raw','EXISTS','rlsplit_correct_'+RID+':expected_workers').strip()=='0'
def ledger_ok(job):
    return read(job/'intent.json')['ledger']==sha(LEDGER)==sha(NEW.trainer/'ops/recovery_attempts.json')
def stopped():
    s=marker()
    assert s==7651 and not END.exists()
    history=read(LEDGER)
    assert [a['step'] for a in history]==[7561,7630,s] and history[-1]['reason']=='trainer CUDA OOM'
    assert LEDGER.read_bytes()==(NEW.trainer/'ops/recovery_attempts.json').read_bytes()
    training_locks_free()
    driver=RUN/'driver_started.json'
    if driver.exists():
        assert not any(P('/proc',str(pid)).exists() for pid in read(driver).values())
        # The native recovery classifier is CPU-only.
        code="import sys;sys.path.insert(0,sys.argv[1]);import recover_r2 as r;assert r.cause(r.R,7651)=='trainer CUDA OOM'"
        output('env','CUDA_VISIBLE_DEVICES=','WR2_R3_LINEAGE=A',DR,'-IB','-c',code,str(OPS),timeout=30)
    else:
        state=read(OPS/'state.json')
        assert state['status']=='GPU1 preflight' and state['step']==s
        cfg=P(state['resume'])
        assert cfg.parent.parent==RUN/'segments' and cfg.parent.name.startswith(f'step{s}_')
        assert cfg.stat().st_mtime>=history[-1]['time']
        assert read(cfg)['trainer']['resume_from_path']==str(RUN/f'checkpoints/global_step_{s}')
        proof=read(cfg.parent/'proof.json')
        assert proof['step']==s and proof['config']==sha(cfg)
        logpath=RUN/'chunk_screen.log'
        assert logpath.stat().st_mtime>=cfg.stat().st_mtime and not (RUN/'train.log').exists()
        assert logpath.read_text().rstrip().endswith('readiness deadline reached')
    for f in P('/proc').glob('[0-9]*/cmdline'):
        try:
            if f.stat().st_uid!=os.getuid():continue
            cmd=f.read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError):continue
        if any(x.endswith(b'/segment_r2.sh') or b'run_ppo(' in x or b'kernel.main_kernel' in x for x in cmd):
            assert not any(bytes(root) in x for x in cmd for root in (RUN,OLD.trainer,NEW.trainer)),f
    c=RUN/'checkpoints'
    cp=c/f'global_step_{s}'
    sizes=read(c/f'bn_verified/{s}.json')['sizes']
    assert len(sizes)==5 and all((cp/k).stat().st_size==v>0 for k,v in sizes.items())
    ssd=P(OLD.config['ssd'])
    for root in (ssd,ssd/'milestones',c,c/'milestone_checkpoints'):
        for path in root.glob('global_step_*'):
            if path.name[12:].isdigit() and int(path.name[12:])>s:
                assert not (path/'.ssd_written').exists() and not all((path/k).is_file() for k in sizes)
    assert not any(int(p.stem)>s for p in (c/'bn_verified').glob('*.json') if p.stem.isdigit())
    return s
def from_stopped(job):
    s=stopped()
    def finished():
        observers(s)
        quiet(OLD)
        return True
    until(clock()+5400,finished)
    authorized()
    assert stopped()==s and watcher(OLD) and empty_key()
    save(job/'inventory.json',inventory(OLD,clock()+10))
    save(job/'intent.json',dict(stopped=True,step=s,driver=None,ledger=sha(LEDGER)))
    return s
def released(job):
    record=read(job/'intent.json')
    if record.get('stopped'):
        assert ledger_ok(job) and stopped()==record['step']
        return record['step']
    assert read(END)==record and ledger_ok(job)
    assert read(RUN/'driver_started.json')==record['driver']
    s=marker()
    assert s in (record['step']-1,record['step'])
    with (RUN/'train.log').open('rb') as f:
        f.seek(max(0,f.seek(0,2)-1048576))
        assert re.search(rb'WR2 stop at verified step '+str(s).encode()+rb'(?!\d)',f.read())
    training_locks_free()
    return s
def training_locks_free():
    assert all(not held(v.trainer/'ops'/f) for v in (OLD,NEW)
               for f in ('controller.lock','recovery.lock','writer.lock'))
    assert all(not held(v.trainer/'handoff.lock') for v in (OLD,NEW))
    assert not held(RUN/'checkpoints/.archive.lock')
    assert not held(RUN.parents[1]/'runs/q35_cufix4000_gpu1offload.lock')
def start_owner(v,s,job):
    assert marker()==s and released(job)==s and ledger_ok(job)
    assert os.environ['WR2_R3_LINEAGE']=='A' and os.environ['WR2_RUNNABLE']=='1'
    sys.path.insert(0,str(v.trainer/'ops'))
    import recover_r2 as r
    assert r.HERE==v.trainer/'ops' and r.R==RUN and r.LEDGER.read_bytes()==LEDGER.read_bytes()
    assert r.READY==v.deploy/'ready7.py' and r.SNAP==v.root
    with r.exclusive(r.HERE/'recovery.lock'):
        with r.exclusive(r.HERE/'controller.lock'):
            r.sealed()
            assert r.no_driver() and r.verified()==s==r.latest()
            assert r.cause(RUN,s) in ((None,'trainer CUDA OOM') if read(job/'intent.json').get('stopped') else (None,))
            v.helper['pool_once'](RID,v.root,clock()+12)
            v.helper['gpu'](clock()+8)
            try:
                end=r.launch(s,None)
                if end==r.TARGET:
                    r.note('training complete',step=end)
                    return
            except Exception:
                traceback.print_exc()
                if not r.cause(RUN,r.verified()):raise
        if v.new and not (job/'resumed.json').exists():
            raise RuntimeError('new trainer exited before verified startup')
        r.follow_owner()
def resume(v,s,job):
    assert released(job)==s
    token='new' if v.new else 'old'
    owner='wr2_gm_'+job.name[-10:]+'_'+token
    sp.run(['screen','-dmS',owner,'-L','-Logfile',job/(token+'_owner.log'),
            'bash',v.trainer/'cpu.sh',P(__file__).resolve(),'--internal','owner',job,token],
           cwd=BASE,env=launch_env(job,owner=True),check=True,timeout=12)
    def verify():
        d=read(RUN/'driver_started.json')
        assert held(v.trainer/'ops/controller.lock') and held(v.trainer/'ops/recovery.lock')
        assert ledger_ok(job) and not END.exists() and d!=read(job/'intent.json')['driver']
        assert identity(d['pid'])['ppid']==d['owner'] and str(v.trainer/'ops/segment_r2.sh') in args(d['owner'])
        assert str(s) in args(d['owner'])
        assert held(RUN/'checkpoints/.archive.lock') and held(RUN.parents[1]/'runs/q35_cufix4000_gpu1offload.lock')
        assert all(os.getpriority(os.PRIO_PROCESS,pid)==0 for pid in (d['pid'],d['owner']))
        assert read(v.trainer/'ssd_writer.json')['owner']==d['owner']
        return d
    d=until(clock()+210,verify)
    save(job/'resumed.json',dict(step=s,version=v.root.name,driver=d,owner=owner))
    log('resumed, driver verified',s,d)

def stop_pool(v,who,job,note):
    # pool_bnd.sh owns the API and 10 worker PIDs. Its EXIT trap stops its own children.
    assert who==control(v)
    descendants=children(who['pid'])
    assert not (POOL.is_symlink() or POOL.parent.is_symlink())
    save(job/(note+'_stop.json'),dict(controller=who,direct=sorted(descendants)))
    pid_signal(who)
    def gone():
        if any(P('/proc',str(p)).exists() for p in descendants|{who['pid']}):return False
        if '.'+LOCK in output('screen','-ls'):return False
        if output('ss','-Hlnt','sport = :18277').strip():return False
        v.helper['release'](v.helper['PORT_LOCK'])
        return True
    until(clock()+50,gone)
def stash(job,tag,v):
    if not POOL.exists():return
    assert not POOL.is_symlink() and POOL.is_dir()
    root=POOL/'profiler_root.txt'
    if root.exists():assert root.read_text().strip()==str(v.root)
    dest=POOL.with_name(POOL.name+'.before_'+tag+'_'+job.name)
    assert not dest.exists()
    POOL.rename(dest)
    log('preserved',dest)
def begin(v,job):
    assert not POOL.exists() and empty_key() and '.'+LOCK not in output('screen','-ls')
    end=clock()+175
    tag='new' if v.new else 'restored'
    env=launch_env(job)
    env['A7_POOL_END']=str(end)
    sp.run(['screen','-dmS',LOCK,'-L','-Logfile',job/(tag+'.log'),'bash',v.deploy/'pool_bnd.sh','correct',RID],
           timeout=10,cwd=BASE,check=True,env=env)
    rec=until(clock()+12,lambda:control(v))
    save(job/(tag+'_pid.json'),rec)
    inv=until(end,lambda:inventory(v,end))
    assert inv['controller']==rec
    save(job/(tag+'_ready.json'),inv)
    assert all(os.getpriority(os.PRIO_PROCESS,pid)==0 for pid in (rec['pid'],*map(int,inv['rows'].values())))
    return inv
def candidate_ok(compare,inspect):
    bad=compare(1)
    if bad:
        again=compare(2)
        require(not again,'persistent discrepancy')
    return inspect()
class NewTrainerStartError(RuntimeError):
    """Installation succeeded. Leave the hand-over for manual repair."""

def transaction(replace,verify,install,restore,restart):
    chosen=OLD
    try:
        replace()
        verify()
        install()
        chosen=NEW
    except BaseException:
        try:restore()
        finally:restart(OLD)
        raise
    try:
        restart(chosen)
    except BaseException as exc:
        raise NewTrainerStartError('installed new service; trainer startup not verified') from exc
def transfer(job,s):
    before,after=cron_switch(True)
    with (job/'original.crontab').open('x') as f:f.write(before)
    assert released(job)==s
    start=clock()
    state={'old_stopped':False}
    def replace():
        observers(s)
        from proof import proof
        proof(job,s)
        observers(s)
        quiet(OLD)
        assert empty_key() and ledger_ok(job)
        inv=inventory(OLD,clock()+10)
        assert inv==read(job/'inventory.json') and released(job)==s
        quiet(OLD)
        state['old_stopped']=True
        stop_pool(OLD,inv['controller'],job,'old')
        stash(job,'upgrade',OLD)
        begin(NEW,job)
    def verify():
        # The wall budget is separate from the 150 s individual task timeout.
        def idle():
            return until(min(start+830,clock()+80),lambda:idle_memory(NEW))
        mem=candidate_ok(lambda n:grade(job,n,start+540),idle)
        save(job/'idle_panel.json',mem)
        mem=candidate_ok(lambda n:grade(job,n,start+800,'real'),idle)
        save(job/'idle.json',mem)
        assert released(job)==s and ledger_ok(job)
    def install():
        checks(NEW)
        observers(s)
        cron_replace(before,after)
        change_watch(OLD,NEW)
        assert output('crontab','-l')==after and watcher(NEW)
        assert idle_memory(NEW)
        assert released(job)==s
    def restore():
        log('reverting service/helpers')
        try:
            current=output('crontab','-l')
            if current==after:cron_replace(after,before)
            else:assert current==before
            try:active=watcher(OLD)
            except (AssertionError,ValueError):active=None
            if not active:change_watch(NEW,OLD)
        finally:
            if state['old_stopped']:
                try:still=control(OLD)
                except (ValueError,AssertionError,FileNotFoundError):still=None
                if still:
                    assert still==read(job/'inventory.json')['controller']
                else:
                    if '.'+LOCK in output('screen','-ls'):
                        pid=read(job/'new_pid.json')
                        stop_pool(NEW,pid,job,'rejected')
                    if POOL.exists():
                        root=POOL/'profiler_root.txt'
                        cur=OLD if root.exists() and root.read_text().strip()==str(OLD.root) else NEW
                        stash(job,'rollback',cur)
                    begin(OLD,job)
            inventory(OLD,clock()+12)
    transaction(replace,verify,install,restore,lambda v:resume(v,s,job))
def request(job):
    authorized()
    previous=marker()
    def edge():
        s=marker()
        if s<=previous or s%50>=47:return False
        observers(s)
        return s
    s=until(clock()+1800,edge)
    assert not END.exists()
    assert held(OPS/'controller.lock') and held(OPS/'recovery.lock')
    assert watcher(OLD) and empty_key()
    inv=inventory(OLD,clock()+10)
    assert len(read(LEDGER))==2
    d=read(RUN/'driver_started.json')
    assert identity(d['pid'])['ppid']==d['owner'] and str(OPS/'segment_r2.sh') in args(d['owner'])
    save(job/'inventory.json',inv)
    msg=dict(step=s+1,driver=d,time=time.time(),ledger=sha(LEDGER),reason='planned grading memory change',job=str(job))
    save(job/'intent.json',msg)
    src=RUN/('.gm_'+job.name)
    save(src,msg)
    authorized()
    observers(s)
    assert s==marker() and d==read(RUN/'driver_started.json')
    assert held(OPS/'slot_report.lock') and not held(NEW.trainer/'ops/slot_report.lock')
    assert not held(NEW.trainer/'ops/controller.lock') and not held(NEW.trainer/'ops/recovery.lock')
    os.link(src,END)
def dry(already_stopped=False):
    for v in (OLD,NEW):
        checks(v)
        log('checks',v.root.name,'preflight paths match',paths_pin(v))
    assert paths_pin(OLD) and paths_pin(NEW)
    assert LEDGER.read_bytes()==(NEW.trainer/'ops/recovery_attempts.json').read_bytes()
    if already_stopped:log('verified stopped state',stopped(),'wait for graded join up to 5400 s')
    else:assert len(read(LEDGER))==2
    assert not any(held(NEW.trainer/'ops'/f) for f in ('controller.lock','recovery.lock','writer.lock','slot_report.lock'))
    assert not held(NEW.trainer/'handoff.lock')
    if not already_stopped:assert held(OPS/'controller.lock') and held(OPS/'recovery.lock')
    assert held(OPS/'slot_report.lock')
    assert not END.exists()
    assert watcher(OLD)
    cron_switch(True)
    inv=inventory(OLD,clock()+12)
    log('GET only',RID,18277,'leader',inv['controller']['pid'],'workers',len(inv['rows']),
        'verified save',marker(),'recoveries used',len(read(LEDGER)))
    panel=[json.loads(x) for x in PANEL.read_text().splitlines()]
    assert len(panel)==111 and len({(r['problem'],r['sample']) for r in panel})==100
    log('panel',sha(PANEL),'100 distinct answers + 11 BN eval-mode checks')
    rows=[json.loads(l) for l in REAL.read_text().splitlines()]
    assert len({r['task'] for r in rows})==len(rows)==45 and all(r['result'] for r in rows)
    assert sum(r['in_window'] for r in rows)==42 and sum('cuda_llm_273239' in r['rows'] for r in rows)==16
    log('7631 real',sha(REAL),'45 stored worker requests + results, including all 16 CE')
    log('restart ledger identical',sha(LEDGER),'default socket bytes',len(bytes(NEW.trainer/'tmp'/('x'*36))))
    log('prepared execution nice 0 only; current NI',os.getpriority(os.PRIO_PROCESS,0))
    try: observers(marker())
    except Exception as e:log('NOT eligible to stop: observer check',repr(e))
    else:log('observer gates pass at this instant; recheck at fresh edge and before stopping pool')
    log('approval present',APPROVAL.exists(),'no changes or live panel submissions')
def main():
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group()
    a.add_argument('--from-stopped',action='store_true')
    g.add_argument('--dry-run',action='store_true')
    g.add_argument('--execute',action='store_true')
    g.add_argument('--internal',nargs=3)
    opt=a.parse_args()
    if not opt.execute and not opt.internal:return dry(opt.from_stopped)
    require(os.getpriority(os.PRIO_PROCESS,0)==0,'swap must run at nice 0')
    if opt.internal:
        kind,folder,mode=opt.internal
        job=P(folder).resolve()
        assert job.parent==HERE and re.fullmatch('job_[0-9]{19}',job.name)
        assert read(job/'auth.json')['sha256']==sha(HERE/'SWAP.sha256')
        assert job.stat().st_uid==os.getuid() and not job.stat().st_mode&0o077
        assert APPROVAL.is_file() and read(APPROVAL)==read(job/'auth.json')
        assert sha(PANEL)==read(job/'auth.json')['panel']
        s=released(job)
        if kind=='owner':
            assert mode in ('old','new')
            return start_owner(NEW if mode=='new' else OLD,s,job)
        assert kind in ('panel','real') and mode in ('1','2') and paths_pin(NEW)
        assert read(job/'new_pid.json')==control(NEW)
        assert sha(REAL)==read(job/'auth.json')['real']
        observers(s)
        if kind=='real':
            import asyncio, real_control
            return asyncio.run(real_control.run(job,int(mode)))
        return panel_pass(job,int(mode))
    require(sys.executable=='/usr/bin/python3','use /usr/bin/python3 -IB at nice 0')
    auth=authorized()
    dry(opt.from_stopped)
    os.umask(0o077)
    with (HERE/'swap.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job=HERE/('job_'+str(time.time_ns()))
        job.mkdir(mode=0o700)
        save(job/'auth.json',auth)
        if opt.from_stopped:s=from_stopped(job)
        else:request(job)
        # Never abandon a posted planned stop or take over another controller.
        while not opt.from_stopped:
            try:
                s=until(clock()+300,lambda:released(job))
                break
            except TimeoutError:log('ALERT pending verified stop, no signals or service changes')
        save(job/'released.json',dict(step=s))
        try:transfer(job,s)
        except NewTrainerStartError:
            log('ALERT new trainer startup failed after installation; no retry or rollback; manual repair required',s,job)
            save(job/'failure.json',dict(error=traceback.format_exc(),step=s))
            raise SystemExit(1)
        except BaseException:
            save(job/'failure.json',dict(error=traceback.format_exc(),step=s))
            if not (job/'resumed.json').exists() and not (job/'old_stop.json').exists():
                resume(OLD,s,job)
            raise
if __name__=='__main__':main()
