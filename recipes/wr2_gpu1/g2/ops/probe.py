from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/'wr2_segments'))
from pause import *
from eval_loop import stable,free
import panel as p,subprocess,asyncio
sealed()
st=p.st
st.STEP=7000
st.MODEL=R/'measure/step7000/model'
st.DEST=O/'probe'
st.DEST.mkdir(exist_ok=True)
st.seed=p.seed
jobs=readj(O/'rows.json')
st.jobs=lambda:jobs if verified()<7047 else []
h=st.MODEL/'export_verified.json'
assert readj(h)['source']['actor_sha256']==readj(C/'bn_verified/7000.json')['sha256'][MODEL]
assert len(jobs)==24 and all(st.sha(t['reference'].strip())==t['ref_sha'] and t['state']=='both' for t in jobs)
assert not [t['id'] for t in jobs if t['ref_sha'] in readj(D/'wr2_bn_targets.json')]
def gated():
    for t in jobs:
        if verified()>=7047:break
        yield t
if __name__=='__main__' and len(sys.argv)>1:
    import infer,vllm
    from unittest.mock import patch
    llm=vllm.LLM
    def engine(**kw):
        kw['gpu_memory_utilization']=.1
        stable()
        assert verified()<7047
        return llm(**kw)
    with patch.object(infer,'jobs',gated),patch.object(vllm,'LLM',engine):
        infer.produce()
elif __name__=='__main__':
    assert sha(st.MODEL/'model.safetensors')==readj(h)['model_sha256']
    with (HERE/'measure/generation.lock').open('a') as lock,(R/'measure/generation.lock').open('a') as old:
        for f in (lock,old):fcntl.flock(f,fcntl.LOCK_EX)
        subprocess.run([PY,'-B','-u',__file__,'infer'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,BN_BRIDGE_GATE=sha(h)),check=True)
        for t in jobs:
            if verified()>=7047:break
            st.jobs=lambda:[t]
            asyncio.run(p.grade_all(readj(h)['model_sha256']))
    print('finished',time.ctime())
