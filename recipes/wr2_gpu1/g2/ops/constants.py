"""Continue the existing five-step observer after its last window."""
from pause import *
from switch import exclusive,busy
from observe_wr2 import record_window,Tokenizer
with exclusive(HERE/'constants.lock'):
    sealed()
    while busy(D/'observations.lock'):time.sleep(10)
    tok=Tokenizer.from_file(str(Path(config()['actor_rollout_ref']['model']['path'])/'tokenizer.json'))
    for step in range(7005,10001,5):
        while verified()<step:time.sleep(10)
        path=R/f'constants/{step}.json'
        if path.exists() and not readj(path)['missing']:continue
        try:record_window(step,tok)
        except Exception:
            import traceback
            atomic(HERE/f'constant_error_{step}.txt',traceback.format_exc())

