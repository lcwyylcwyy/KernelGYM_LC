"""Non-XML WR2 split. Never copy the BN stream or queue."""
from paths import *
import tempfile,shutil,zipfile
BN=D.parent/'ladder_return_6850'
SRC=R.parent/'bn6850_ls_gg_v1'
OLD_RUN=Path('/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_wr2_261222_082413_4053889')
S=7000
TARGET=10000
GPU="GPU-c3f56bd5-f39b-9469-eece-14dad2a09604"
READY=Path("/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/deploy/ready7.py")
SNAP=Path("/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/snapshots/a7015a0ab24bdc30586b1a8cc37d1127196af928ac440925f75f9fd19874152c")
DATA=Path('/home/lingc1/training_runs/bn_curriculum_pilot_20261220/data_wr2/candidate_merged_wr2.parquet')
POOL="g1wd_261221_bnd"
INHERIT=(MODEL,OPT,EXTRA)
def grade_source(step,proof):
    if step not in (6800,6850):return proof['branch']==str(BN)
    folder=SRC/f'measure/ladder_open/{step}'
    stamps=readj(BN/'baselines.json')
    return (proof==readj(folder/'grading_done.json') and
            all(stamps[str(folder/k)]==sha(folder/k) for k in ('joined.json','grading_done.json')))
def config():
    old=readj(OLD_RUN/'launch_manifest.json')
    assert old["config_sha256"]==sha(OLD_RUN/"resolved_config.json")
    c=readj(OLD_RUN/'resolved_config.json')
    assert c["data"]["train_files"]==[str(DATA)] and c["data"]["seed"]==42
    assert c["data"]["shuffle"] and c["data"]["apply_chat_template_kwargs"]["enable_thinking"]
    assert c["reward_model"]["turn1_semantic_coverage_reward"]["coverage_floor"]==.95
    assert not c["reward_model"]["run_performance"] and c["reward_model"]["server_url"]=="http://127.0.0.1:18277"
    assert c["trainer"]["resume_mode"]=="resume_path" and c["trainer"]["save_freq"]==1
    c["trainer"].update(max_actor_ckpt_to_keep=None,total_training_steps=TARGET,
                         resume_from_path=str(C/stepname(S)))
    def scoped(x,name):
        if isinstance(x,dict):return {k:scoped(v,name) for k,v in x.items()}
        if isinstance(x,list):return [scoped(v,name) for v in x]
        if isinstance(x,str):
            if x==name.name:return R.name
            if x.startswith(str(name)+"/"):return str(R/x[len(str(name))+1:])
        return x
    c=scoped(c,OLD_RUN)
    assert sha(SRC/'resolved_config.json')==readj(SRC/'launch_manifest.json')['config_sha256']
    prior=scoped(readj(SRC/"resolved_config.json"),SRC)
    prior["data"]["train_files"]=[str(DATA)]
    prior["trainer"]["resume_from_path"]=str(C/stepname(S))
    assert prior["trainer"]["total_training_steps"]==7000
    prior["trainer"]["total_training_steps"]=TARGET
    assert prior==c
    return c
def seal():
    from importlib.metadata import version
    manifest=readj(OLD_RUN/'launch_manifest.json')
    assert sys.executable==PY and all(version(k)==v for k,v in manifest["versions"].items())
    assert sha(DATA)=="bbf7cbd414a4336abdbe6e4c7b5c7dfe11b42e584ccb52d8929d9d2845a8c79e"
    import pyarrow.parquet as pq
    assert pq.ParquetFile(DATA).metadata.num_rows==81288
    paths=[p for p in (D/'drkernel').rglob('*.py') if p.is_file()]+list(D.glob("*.py"))+list(D.glob("*.sh"))
    kb=SNAP/"kernelgym/toolkit/kernelbench"
    paths+=[D/"training_bridge.json",READY,kb/"bn_dual.py",kb/"bn_dual_hashes.py",BN/"cpu.sh",BN/"supervise.py",BN/"schedule.py",BN/"evaluate.py"]
    paths+=[D/p for p in ("review.parquet","review.json","wr2_bn_targets.json","heldout.json","extra_eps.json","panel_guard.json")]
    paths+=[BN/p for p in ('branch_pins.json','baselines.json','data_map.jsonl','data.json','drkernel/kernel/eps_loader.py')]
    assert not (D/"drkernel/verl").is_symlink()
    paths.extend((D/'ops').glob('*.py'))
    paths.extend((D/'ops').glob('*.sh'))
    paths.extend(D/p for p in ['eligible.json','cut.json','preview.json','runnable.json','runnable.parquet'])
    paths.extend(D/p for p in ('special.json','special.parquet','review_plus.json','review_plus.parquet'))
    paths.extend(p for p in (D/'drkernel').rglob('*') if p.is_file() and
                 (p.suffix in ('.yaml','.yml','.json','.jinja2','.typed') or p.name=='version'))
    if (D/'extra_review_r2.json').exists():paths.append(D/'extra_review_r2.json')
    return {str(p):sha(p) for p in sorted(paths)}
def loader():
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torch.utils.data import RandomSampler
    ds=range(81287)
    return StatefulDataLoader(ds,batch_size=4,drop_last=True,sampler=RandomSampler(ds,generator=torch.Generator().manual_seed(42)))

