from switch_slot import *
import switch_slot as su
from unittest.mock import patch
from kernel.runnable_slot import Practice,check_saved
from kernel.wr2_review import Review
assert not os.environ['CUDA_VISIBLE_DEVICES']
validate()
step=verified()
assert R.name==N.name==('wr2_after6950' if LINEAGE=='A' else 'wr2_from7000_r3')
assert resolved(step)['trainer']['default_local_dir']==str(C)
assert not (HERE/'authorized.json').exists()
q=checkpoint(step)
replay(step)
with pin(step) as p:
    v=torch.load(p/QUEUE,map_location='cpu',weights_only=False)['wr2_review']
Review(v,step+1)
i=(step//2)*2+1
try:check_saved(v,i)
except (KeyError,AssertionError):pass
else:raise AssertionError('missing state')
trial=Practice(v,i)
trial.propose()
check_saved(v,i)
for order,src,both,expected in [(A,'A',40,True),(A,'B',30,False),(TOKEN,'B',36,True),(TOKEN,'B',37,False),(TOKEN,'A',20,False),('','A',35,False)]:
    try:gate(order,dict(step=7050,rows=[1]*11,totals=[0,0,both]),src)
    except AssertionError:assert not expected
    else:assert expected
for branch in ('A','B'):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        c=root/'checkpoints';n=root/'nvme'
        (c/'bn_verified').mkdir(parents=True)
        atomic(c/'bn_verified/LATEST','7057')
        atomic(c/'latest_checkpointed_iteration.txt','7057')
        dest=n/stepname(7058)
        dest.mkdir(parents=True)
        (c/dest.name).symlink_to(dest)
        atomic(dest/'.ssd_written',dict(step=7058))
        atomic(root/'ssd_writer_error.txt','failed first save')
        with patch.multiple(su,C=c,N=n,HERE=root,OLDROOT=root,LINEAGE=branch,no_driver=lambda:True),patch('os.execve') as exe:
            fallback(7057,7057 if branch=='A' else 7000,'failed test')
            assert exe.call_count==1 and exe.call_args.args[1][-1]=='7057'
            assert 'WR2_R3_LINEAGE' not in exe.call_args.args[2]
            assert readj(root/'fallback.json')['restore']==7057
            assert readstep(root)==(7057,7057) and len(list(n.glob('*/.ssd_written')))==1
            assert bool(list(dest.iterdir()))==(branch=='B')
            atomic(root/'first_verified.json',dict(step=7058))
            try:fallback(7057,7057,'incorrect rewind')
            except AssertionError:pass
            else:raise AssertionError('rewind after success')
            assert exe.call_count==1
print('PASS',LINEAGE,q,'gate, invalid first-save veto, preserved evidence, mocked R2 return, no double start')

