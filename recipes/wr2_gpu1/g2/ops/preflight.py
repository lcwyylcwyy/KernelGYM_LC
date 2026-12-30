from pause import *
import ready
TARGET=10000
def evaluator(pid):
    try:
        process=Path('/proc',str(pid))
        if process.stat().st_uid!=os.getuid():return False
        for _ in range(6):
            cmd=(process/'cmdline').read_bytes().split(b'\0')
            if LINEAGE=='A' and any(a.endswith(b'/wr2_segments/eval_loop.py') for a in cmd) and (process/'cwd').resolve()==D.parent/'wr2_after6950':return True
            if (b'observe_panel7000.py' in cmd and (process/'cwd').resolve()==D and process.name=='85124'):return True
            if os.fsencode(D/'ops/eval_loop.py') in cmd and (process/'cwd').resolve()==D:return True
            process=Path('/proc',(process/'stat').read_text().rsplit(')',1)[1].split()[1])
        return False
    except (FileNotFoundError,ProcessLookupError,PermissionError):return False
def resolved(step):
    assert S<=step<TARGET
    cfg=config()
    cfg['trainer']['total_training_steps']=TARGET
    cfg["trainer"]["resume_from_path"]=str(C/stepname(step))
    assert cfg["actor_rollout_ref"]["actor"]["checkpoint"]["load_contents"]==["model","optimizer","extra"]
    assert not cfg["trainer"]["del_local_ckpt_after_load"]
    return cfg
if __name__=="__main__":
    step=int(sys.argv[1])
    sealed()
    assert verified()==latest()==step and readj(Path(sys.argv[2]))==resolved(step)
    # Only the checkpoint assertion of this child process changes. prepare.S remains 6950.
    import runpy
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU and not (R/'driver_started.json').exists()
    assert readj(R/'launch_manifest.json')['config_sha256']==sha(R/'resolved_config.json')
    assert shutil.disk_usage(N).free>65*G and shutil.disk_usage(R).free>100*G and shutil.disk_usage('/dev/shm').free>=4*G
    helper=runpy.run_path(str(READY))
    def check(end):
        rows=helper['pool_once'](POOL,SNAP,end)
        pids=helper['readcmd'](end,'timeout','20','nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits').decode().split()
        for pid in pids:
            assert pid.isdigit() and (evaluator(pid) or str(helper['process'](pid)[0]) in rows.values()),pid
        helper['gpu'](end)
    helper['wait'](check,time.monotonic()+75)

