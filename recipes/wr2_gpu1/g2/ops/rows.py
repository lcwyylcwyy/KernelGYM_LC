import sys,os
from pathlib import Path
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/'wr2_segments'))
from pause import *
import ast,torch,math,copy,re,pyarrow.parquet as pq
from kernel.bridge_grade import SNAP,fingerprint
from kernel.ladder_switch import switched
from transformers import AutoTokenizer
assert not os.environ['CUDA_VISIBLE_DEVICES']
sealed()
torch.set_grad_enabled(False)
torch.set_num_threads(1)
val=Path('/mnt/data/lingc1/rl_correct/eval_cufix6500_rtxgpu1_shared_20261217/step6500/turn1_generations.jsonl')
refs={x['problem_id']:x['reference_code'] for x in map(json.loads,val.open()) if x['sample_id']==0}
assert len(refs)==100
used=set()
shapes=set()
sigs=set()
def sig(src):
    tree=ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n,ast.Attribute) and ast.unparse(n.value)=='self':n.attr='member'
        if isinstance(n,ast.Name) and n.id not in ('nn','torch','self'):n.id='v'
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()
def reserve(src):
    used.add(fingerprint(src))
    if 'BatchNorm' not in src:return
    sigs.add(sig(src))
    for m in re.findall(r'(?:randn|rand|ones|zeros|empty)\s*\(\s*\(?([0-9, ]+)',src):
        shapes.add(tuple(int(x) for x in m.split(',') if x.strip()))
def hook(_,ins,out):
    for x in (*ins,out):
        if torch.is_tensor(x):shapes.add(tuple(x.shape))
with torch.device('meta'):
    for src in refs.values():
        reserve(src)
        d={}
        exec(src,d)
        model=d['Model'](*d['get_init_inputs']())
        for m in model.modules():m.register_forward_hook(hook)
        model(*d['get_inputs']())
for file in (DATA,D/'review.parquet'):
    for b in pq.ParquetFile(file).iter_batches(512,columns=['reward_model.ground_truth']):
        for x in b.to_pylist():reserve(x['reward_model']['ground_truth'])
bridge=readj(D/'training_bridge.json')
for t in bridge+readj(D/'heldout.json')+readj(HERE/'candidates.json'):
    reserve(t['reference'])
    for k in ('shape','bn_shape'):
        if t.get(k):shapes.add(tuple(t[k]))
template=bridge[-1]
tok=AutoTokenizer.from_pretrained(config()['actor_rollout_ref']['model']['path'],local_files_only=True)
items=[]
for i,c in enumerate([12,16,18,20,24,28,4,6,8,9,10,12,7,11,13,17,19,23,25,27,29,31,33,35]):
    k=['G1','G2','S1','S2'][i//6]
    gn=i<12
    first=9<=i<12
    g=[3,4,3,5,6,7,2,3,4,3,2,4][i] if gn else 0
    dims=[(),(17,),(9,7),(5,7,3),(11,),(5,9)][i%6]
    n=i+13
    while (n,c,*dims) in shapes:n+=1
    shape=(n,c,*dims)
    alias=['norm','feat_bn','bn1','normalizer','bn','layer_bn'][i%6]
    attr=['adj','offset','bias','shift','delta','beta'][i%6]
    affine=k!='S1'
    layer=f'nn.BatchNorm{max(1,len(dims))}d({c}, affine={affine})'
    post=f'nn.GroupNorm({g}, {c})' if gn else 'nn.Parameter(torch.randn(1))'
    a,b=f'self.{alias}',f'self.{attr}'
    if first:a,b=b,a
    op=f'{b}(z)' if gn else ('z + '+b if i%2 else b+' + z')
    hint={'G1':'        # training: use batch statistics and update running_mean, running_var and num_batches_tracked\n        # eval: use the stored buffers and change nothing\n','S2':f'        # self.{attr} has one element; broadcast it across all batches, channels and spatial positions.\n'}.get(k,'')
    body=[f'z = {a}(x)\n        return {op}',f'return '+op.replace('z',a+'(x)'),f'z = {a}(x)\n        y = {op}\n        return y'][i%3]
    src=f"""import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.{alias} = {layer}
        self.{attr} = {post}

    def forward(self, x):
{hint}        {body}

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn({shape}) * 0.004]
"""
    assert fingerprint(src) not in used and sig(src) not in sigs and shape not in shapes
    reserve(src)
    msg=copy.deepcopy(template['messages'])
    msg[0]['content']=msg[0]['content'].replace(template['reference'],src)
    text=tok.apply_chat_template(msg,tokenize=False,enable_thinking=True,add_generation_prompt=True)
    nt=len(tok.encode(text,add_special_tokens=False))
    assert text.count(src)==1 and nt<=2048 and text.endswith('<think>\n')
    task=dict(id=393000+i,pair=393000+i,shape=list(shape),bn_shape=list(shape),channels=c,per=math.prod(shape)//c,reference=src,ref_sha=fingerprint(src),alias=alias,projection=None,kind=k,variant=i,rank=len(shape),rung='5',source='supply',state='both',constructor=False,mode_explicit=False,aid=k,hint=bool(hint),eps=1e-5,momentum=.1,samples=8,cell=f'{k}_{i}',affine=affine,messages=msg,prompt_tokens=nt,origin='generated',num_groups=g,eps_certified=False,args=[])
    a1,b1=switched(src,src.replace('class Model(','class ModelNew('),SNAP,task)
    u,v={},{}
    exec(a1,u);exec(b1,v)
    torch.manual_seed(i)
    ref=u['Model']()
    torch.manual_seed(i)
    ans=v['ModelNew']()
    x=u['get_inputs']()[0]
    assert -16<x.min()<0<x.max()<16 and x.is_contiguous()
    for seed in range(32):
        torch.manual_seed(seed)
        test=u['get_inputs']()[0]
        assert -16<test.min()<0<test.max()<16
    outputs=[]
    for _ in range(6):
        y=ref(x.clone())
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y,ans(x.clone()))
        outputs.append(y)
    assert not torch.allclose(*outputs[:2],rtol=.01,atol=.01),i
    items.append(task)
assert len(items)==24
atomic(O/'rows.json',items)
print('PASS',len(items),len(used),len(sigs),len(shapes),max(t['prompt_tokens'] for t in items))
