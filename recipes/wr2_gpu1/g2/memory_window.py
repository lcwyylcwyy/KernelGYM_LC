"""GPU1 BN branch only: distinguish transient pressure from sustained low VRAM."""
import json, os, re, time
from paths import G, atomic

def tail(log, offset=0):
    try:
        with log.open('rb') as f:
            f.seek(max(offset,os.fstat(f.fileno()).st_size-1024*1024))
            return f.read(1024*1024).decode(errors='replace')
    except OSError:
        return ''

def pending(log, offset=0):
    # Only local trainer-side evidence. No API or Redis calls.
    opened={}
    for m in re.finditer(r'(POST /evaluate resp=2\d+ |pending_tasks: |STATUS )task_id=([\w.-]+)(?: -> (\w+))?',tail(log,offset)):
        kind,key,status=m.groups()
        if kind=='STATUS ' and status in ('completed','failed','error','timeout','cancelled'):
            opened.pop(key,None)
        else:opened[key]=1
    return list(opened)[-48:]

def record_exit(root,log,offset,step,rc):
    text=tail(log,offset)
    if re.search(r'(?m)^(?:\x1b\[[0-9;]*m|\([^\n)]*pid=\d+\)|\s)*(?:torch\.(?:cuda\.)?OutOfMemoryError:|RuntimeError: CUDA out of memory)',text):
        atomic(root/f'trainer_oom_{step}_{time.time_ns()}.json',
               dict(step=step,time=time.ctime(),exit_code=rc,live_request_ids=pending(log,offset)))

def log_dip(root,event):
    path=root/'mem_dips.jsonl'
    with path.open('a') as f:
        f.write(json.dumps(event)+'\n')
        f.flush()
        os.fsync(f.fileno())
    step=event['verified_step']
    count=sum(step-10 < json.loads(line)['verified_step'] <= step for line in path.read_text().splitlines() if line)
    if count>=3:
        atomic(root/'mem_dips_alert.md',f'[KNOWN] {time.ctime()} GPU1: verified steps {step-9}..{step}: {count} transient dips below 8 GiB; alert only.\n')

def watch(read_free,alive,verified,heartbeat,hold,ids,root,clock=time.monotonic,sleep=time.sleep):
    window_min=float('inf')
    start=None
    next_beat=0
    while alive():
        free=read_free()
        now=clock()
        window_min=min(window_min,free)
        if free < 8*G:
            if start is None:
                start=now
                warning=None
                floor=free
                event=dict(start=time.time(),start_local=time.ctime(),start_step=verified(),live_request_ids=ids())
            floor=min(floor,free)
        if start is not None and now-start>60 and warning is None:
            warning=root/f'mem_dip_alert_{event["start_step"]}_{time.time_ns()}.json'
            event.update(length_s=round(now-start,4),minimum_free_gib=floor/G,verified_step=verified(),
                         live_request_ids=sorted(set(event['live_request_ids'])|set(ids())))
            atomic(warning,event)
        if start is not None and (free>=8*G or now-start>=600):
            step=verified()
            event.update(length_s=round(now-start,4),minimum_free_gib=floor/G,verified_step=step,
                         live_request_ids=sorted(set(event['live_request_ids'])|set(ids())))
            if warning is not None:
                atomic(warning,event)
            if free < 8*G:
                heartbeat(step,window_min/G,now-start)
                atomic(root/f'mem_sustained_{step}_{time.time_ns()}.json',event)
                hold(step,f'GPU1 free < 8 GiB for {now-start:.2f}s, minimum {floor/G:.2f} GiB, local request IDs {event["live_request_ids"]}')
                return
            log_dip(root,event)
            start=None
        if now>=next_beat:
            heartbeat(verified(),window_min/G,0 if start is None else now-start)
            window_min=float('inf')
            next_beat=now+5
        sleep(.25)
