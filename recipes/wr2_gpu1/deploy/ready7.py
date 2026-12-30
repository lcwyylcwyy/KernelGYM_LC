"""Read-only infrastructure observations for 18277. No task submission or process signalling."""
import fcntl
import hashlib
import json
import os
from pathlib import Path as P
import subprocess as sp
import sys
import time

if not __debug__:
    raise RuntimeError("assertions must be enabled")
A = P(__file__).resolve().parent
GPU = "GPU-c3f56bd5-f39b-9469-eece-14dad2a09604"
ROOT = P("/home/lingc1/training_runs/rl_profiler_split_20261124")
V3, V2 = P("/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/snapshots/a7015a0ab24bdc30586b1a8cc37d1127196af928ac440925f75f9fd19874152c"), P("/home/lingc1/training_runs/rl_profiler_snapshots/c11b0c3bfb70505dab4ad271ef39b97aa7afb4cef3d14ef6c14a267c970f155b")
OLD = P("/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_261220_restore6")
TRAIN_LOCK = OLD.parent / "q35_cufix4000_gpu1offload.lock"
PORT_LOCK = ROOT / "port_18277.lock"
R4, V7, R7 = "g1wd_261220_r4", "g1wd_261220_v7", "g1wd_261220_r7"


class Pending(Exception):
    """Incomplete observation, not an identity or verdict mismatch."""


def need(condition, message):
    if not condition:
        raise Pending(message)


def remaining(end):
    left = end - time.monotonic()
    if left <= 0:
        raise SystemExit("readiness deadline reached")
    return left


def wait(check, end, streak=1):
    count, last = 0, None
    while True:
        remaining(end)
        try:
            observation = check(end)
        except (Pending, OSError, sp.TimeoutExpired) as exc:
            print(time.strftime("%T"), "not ready:", str(exc)[:220], file=sys.stderr, flush=True)
            count, last = 0, None
        else:
            remaining(end)
            count = count + 1 if observation == last else 1
            last = observation
            if count == streak:
                return observation
        time.sleep(min(2, remaining(end)))


def readcmd(end, *args):
    result = sp.run(args, capture_output=True, timeout=remaining(end))
    need(result.returncode == 0, f"{args[0]} rc={result.returncode}: {result.stderr[:150]}")
    return result.stdout


def get(path, end):
    seconds = min(15, remaining(end))
    raw = readcmd(end, "curl", "-q", "--noproxy", "*", "-sS", "--max-time", str(seconds),
                  "-w", r"\n%{http_code}", "http://127.0.0.1:18277/" + path)
    body, _, code = raw.rpartition(b"\n")
    need(code.isdigit() and len(code) == 3, "incomplete HTTP status")
    status = int(code)
    need(status not in (0, 408, 425, 429) and status < 500 and
         not (status == 404 and path.startswith(("results/", "status/"))), f"{path}: HTTP {status}")
    assert status == 200, (path, status)
    try:
        obj = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise Pending(f"incomplete JSON: {path}") from exc
    need(isinstance(obj, dict), f"not a JSON object: {path}")
    return obj


def result(tid, end):
    def status(deadline):
        row = get("status/" + tid, deadline)
        if "task_id" in row:
            assert row["task_id"] == tid, row
        state = row.get("status")
        if state is not None:
            assert state in ("pending", "running", "queued", "processing", "completed"), row
        need("task_id" in row and state == "completed", f"status={state}")
    wait(status, end)
    # A received result is final; validate it once, outside the retry loop.
    return wait(lambda d: get("results/" + tid, d), end)


def process(pid):
    p = P("/proc") / str(pid)
    stat = (p / "stat").read_text().rsplit(")", 1)[-1].split()
    need(len(stat) >= 20 and stat[0] != "Z", f"{pid} not live")
    cmd = (p / "cmdline").read_bytes()
    env = (p / "environ").read_bytes()
    need(cmd.endswith(b"\0") and env.endswith(b"\0"), f"{pid} incomplete proc")
    return (int(stat[1]), stat[19], hashlib.sha256(cmd).hexdigest(), (p/"cwd").resolve(strict=True),
            cmd.split(b"\0"), dict(e.split(b"=", 1) for e in env.split(b"\0") if b"=" in e))


def validate_env(proc, root, rid):
    _, _, _, cwd, _, env = proc
    assert cwd == root, cwd
    assert env[b"PYTHONPATH"].split(b":")[0] == bytes(root)
    flags = dict(REDIS_KEY_PREFIX="rlsplit_correct_" + rid, CUDA_VISIBLE_DEVICES=GPU,
                 LOG_DIR=str(ROOT / ("correct_" + rid)), API_PORT="18277",
                 KERNELGYM_STAGE_VALIDATION_MODE="active", KERNELGYM_STAGE_VALIDATION_TRIALS="2",
                 KERNELGYM_MEMORY_ADMISSION_GPU_BUDGET_GIB="40",
                 KERNELGYM_TRITON_SEMANTIC_COVERAGE_THRESHOLD="0.5",
                 KERNELGYM_TRITON_AUDIT_FAIL_CLOSED="1")
    for k, expected in flags.items():
        assert env.get(k.encode()) == expected.encode(), k


def registry(rid, root):
    pool = ROOT / ("correct_" + rid)
    assert (pool / "profiler_root.txt").read_text().strip() == str(root)
    if root == V3:
        assert (pool / "profiler_sha256.txt").read_text().strip() == root.name
    else:
        # v2 records the root only. Check the exact LC_ALL=C tree digest instead.
        files = sorted((root/"kernelgym").rglob("*.py"), key=str)
        hashes = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}\n" for f in files)
        assert root == V2 and hashlib.sha256(hashes.encode()).hexdigest() == V2.name
    expected = ("rlsplit_correct_" + rid + "\n").encode() + (root / "bn-training-v1.template").read_bytes().split(b"\n", 1)[1]
    if rid in (V7, R7, R4):
        assert (A / (rid + ".allowlist")).read_bytes() == expected
    assert (pool / "bn-training-v1.allowlist").read_bytes() == expected
    raw = (pool / "workers.tsv").read_text()
    lines = raw.splitlines()
    assert len(lines) <= 10
    rows = {}
    for line in lines:
        parts = line.split("\t")
        need(len(parts) == 3, "incomplete registry row")
        wid, pid, gpu = parts
        assert wid in worker_names(rid) and wid not in rows and pid.isdecimal() and gpu == GPU, parts
        assert pid not in rows.values()
        rows[wid] = pid
    need(raw.endswith("\n") and len(rows) == 10, f"registry={len(rows)}/10")
    return rows


def worker_names(rid):
    return {f"rlc_correct_g1_{i}_{rid}" for i in range(10)}


def pool_once(rid, root, end, health=True):
    if health:
        need(get("health", end).get("status") == "healthy", "health")
    workers = get("workers/status", end)
    assert set(workers) <= worker_names(rid), f"foreign worker(s): {set(workers)-worker_names(rid)}"
    rows = registry(rid, root)
    need(set(workers) == set(rows), f"workers={len(workers)}/10")
    for wid, pid in rows.items():
        state = workers[wid]
        need(isinstance(state, dict) and state.get("status") == "online", wid)
        p = process(pid)
        validate_env(p, root, rid)
        assert b"kernelgym.worker.single_worker" in p[4] and wid.encode() in p[4]
    return rows


def root_for(rid):
    assert rid in (V7, R7, R4)
    return V3 if rid == V7 else V2


def pool(rid, end):
    rows = wait(lambda d: pool_once(rid, root_for(rid), d), end)
    print("pool OK", rid, root_for(rid), len(rows), flush=True)
    return rows


def api_ready(pid, rid, root, end):
    p = process(pid)
    assert p[0] == os.getppid() and b"kernelgym.server.api.server" in p[4]
    validate_env(p, root, rid)
    workers = get("workers/status", end)
    assert not workers, "new namespace unexpectedly occupied"


def release(lock):
    with lock.open("rb") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)


def gone(pids, lock, end):
    for pid in pids:
        try:
            os.stat("/proc/" + str(pid))
        except FileNotFoundError:
            continue
        raise Pending("still live: " + str(pid))
    if lock == PORT_LOCK:
        need(not readcmd(end, "ss", "-Hlnt", "sport = :18277").strip(), "port occupied")
    release(lock)


def gpu(end, idle=False):
    field = "--query-compute-apps=pid" if idle else "--query-gpu=memory.free"
    value = readcmd(end, "timeout", "20", "nvidia-smi", "-i", GPU, field, "--format=csv,noheader,nounits").strip()
    if idle:
        need(not value, "GPU1 not idle")
    else:
        need(value.isdigit() and int(value) >= 80000, f"GPU1 free MiB={value}")
        print("GPU1 free MiB", int(value))


def controller(rid, inv, rows):
    pool = ROOT / ("correct_" + rid)
    parent = inv[0]["pid"]
    direct = [r for r in inv if r["ppid"] == parent]
    assert len(direct) == 12 and {int(v) for v in rows.values()} <= {r["pid"] for r in direct}
    path = P("/proc") / str(parent)
    assert os.path.samefile(path/"fd/9", PORT_LOCK)
    actual = set(map(int, (path / f"task/{parent}/children").read_text().split()))
    assert actual == {r["pid"] for r in direct}, "controller children changed"
    for r in [inv[0], *direct]:
        p = process(r["pid"])
        assert p[:4] == (r["ppid"], r["start"], r["cmd_sha256"], root_for(rid)), r["pid"]
        if r["pid"] == parent:
            assert r["comm"] == "bash" and p[4][-3:-1] == [b"correct", rid.encode()]
        else:
            validate_env(p, root_for(rid), rid)
            if str(r["pid"]) not in rows.values():
                if r["comm"] == "tee":
                    assert bytes(pool/"controller.log") in p[4]
                else:
                    assert b"kernelgym.server.api.server" in p[4]
    return parent


def drain_once(rid, inv, end):
    q = get("queue/status", end)
    rows = pool_once(rid, root_for(rid), end, health=False)
    prefixes, queues = q.get("pending_by_prefix"), q.get("worker_queues")
    need(isinstance(prefixes, dict) and prefixes and isinstance(queues, dict), "incomplete queue data")
    need("rlsplit_correct_" + rid in prefixes, "missing queue prefix")
    assert set(queues) <= set(rows) and set(prefixes) <= {"rlsplit_correct_"+rid, "rlsplit_correct_"+rid+"_legacy"}
    counts = [q.get("pending"), *queues.values(), *prefixes.values()]
    need(all(type(i) is int and i == 0 for i in counts), f"pending/incomplete: {counts}")
    last = {}
    for wid in rows:
        with (ROOT / ("correct_" + rid) / (wid + ".log")).open("rb") as fp:
            fp.seek(-min(fp.seek(0, 2), 512000), 2)
            data = fp.read()
        need(not data or data.endswith(b"\n"), "partial log line")
        notes = [s for s in data.splitlines() if b"Worker "+wid.encode()+b" " in s and b"task " in s]
        last[wid] = notes[-1] if notes else b""
        need(b"processing task " not in last[wid], "active: " + wid)
    need(not readcmd(end, "ss", "-Hnt", "state", "established", "sport = :18277").strip(), "connection")
    parent = controller(rid, inv, rows)
    print(time.strftime("%T"), "clean observation", rid, "controller", parent, flush=True)
    return last


def smoke_origin(rows, end):
    for wid, pid in rows.items():
        children = {child for file in P(f"/proc/{pid}/task").glob("*/children") for child in file.read_text().split()}
        for child in children:
            p = process(child)
            if not any(b"spawn_main" in part for part in p[4]):
                continue
            assert p[0] == int(pid)
            validate_env(p, V3, V7)
            print("spawned child", wid, pid, child, p[1], str(p[3]), flush=True)
            return
    raise Pending("awaiting spawned smoke worker")


def smoke_logs(cases, end):
    log = (ROOT / ("correct_" + V7) / "workers.log").read_text(errors="replace")
    for q in cases.values():
        task = q["task_id"] + "_kernel"
        starts, stops = (log.count(verb + " task " + task) for verb in ("processing", "completed"))
        assert starts <= 1 and stops <= 1, (task, starts, stops)
        need(starts == stops == 1, task)


def manifest(rid, step):
    import watch_cufix_gpu1 as w
    new = rid == V7
    run = P("/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_261220_new7" if new else "/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_261220_restore7")
    assert str(run) == os.environ["CUFIX_RUN_DIR"]
    m, cfg = w.manifest(run)
    assert cfg == w.manifest(OLD)[1] == w.manifest(w.ANCHOR)[1]
    point = OLD / f"checkpoints/global_step_{step}"
    assert str(point) == m["checkpoint"] == os.environ["CUFIX_RESUME_CHECKPOINT"]
    assert step == m["initial_step"] == int((OLD/"checkpoints/latest_checkpointed_iteration.txt").read_text())
    assert w.valid_files(point) and m["final_step"] == 8800 and m["bn_input_probe"] is True
    sha = ("42b0bed7517db438ae3c6630ce8d5db1974899b60649f08c32b479b50d0b42c8" if new else
           "a640e36ac1ad593b25f831ce16993b15bc18e9f636e9c499345bffab0f117bc7")
    assert m["code"] == ("/home/lingc1/training_runs/rl_correct_cufix_write_v3_20261219" if new else "/home/lingc1/training_runs/rl_correct_cufix_write_v2_20261219")
    assert m["stage_credit_protocol"] == ("sampled_write_v3" if new else "sampled_write_v2")
    assert sha == m["stage_credit_client_sha256"] == hashlib.sha256((P(m["code"])/"drkernel/kernel/rewards/reward_client.py").read_bytes()).hexdigest()
    assert m["profiler_redis_prefix"] == "rlsplit_correct_" + rid
    assert P(m["profiler_registry"]) == ROOT / ("correct_" + rid) / "workers.tsv"
    if new:
        assert m["profiler_run_id"] == rid and m["profiler_root"] == str(V3) and m["profiler_py_sha256"] == V3.name
    assert (w.STATE / "paused").is_file()
    print("verified", step, m["stage_credit_protocol"], m["config_sha256"], flush=True)


def trainer_ready(rid, root, end, before=False):
    rows = pool_once(rid, root, end)
    if before:
        release(TRAIN_LOCK)
        release(P.home()/".local/state/drkernel-gpu1-watchdog/watchdog.lock")
    pids = readcmd(end, "timeout", "20", "nvidia-smi", "-i", GPU,
                   "--query-compute-apps=pid", "--format=csv,noheader,nounits").decode().split()
    for pid in pids:
        need(pid.isdigit(), "GPU1 pids unreadable")
        assert str(process(pid)[0]) in rows.values(), f"unexpected GPU1 process: {pid}"
    gpu(end)


def driver(rid, end):
    run = P("/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_261220_new7" if rid == V7 else "/mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_261220_restore7")
    cwd = P("/home/lingc1/training_runs/rl_correct_cufix_write_v3_20261219" if rid == V7 else "/home/lingc1/training_runs/rl_correct_cufix_write_v2_20261219") / "drkernel"
    lines = readcmd(end, "ps", "-eww", "-o", "pid=,args=").splitlines()
    pids = [l.split()[0].decode() for l in lines if l.endswith(b" "+bytes(run/"resolved_config.json")) and b"run_ppo(" in l]
    assert len(pids) <= 1, pids
    need(pids, "waiting for driver")
    p = process(pids[0])
    assert bytes(run/"resolved_config.json") == p[4][-2] and p[3] == cwd
    assert p[5][b"CUFIX_RUN_DIR"] == bytes(run) and p[5][b"CUFIX_PROFILER_RUN_ID"] == rid.encode()
    assert p[5][b"CUDA_VISIBLE_DEVICES"] == GPU.encode()
    assert os.path.samefile(P(f"/proc/{p[0]}/fd/9"), TRAIN_LOCK)
    # flock is taken by the launcher's short-lived flock process. Verify via the open fd and contention.
    try:
        release(TRAIN_LOCK)
    except BlockingIOError:
        print("driver", pids[0], "start", p[1], "parent", p[0], "lock held", flush=True)
        return
    raise AssertionError("driver without trainer lock")


def installed(rid, end):
    import importlib.util
    path = P("/home/lingc1/NVS/KernelGYM_LC/scripts/watch_cufix_gpu1.py")
    spec = importlib.util.spec_from_file_location("installed_watch", path)
    watcher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = watcher
    spec.loader.exec_module(watcher)
    assert path.read_bytes() == (A/("watch_cufix_gpu1.py" if rid == V7 else "watch.original")).read_bytes()
    assert not (watcher.STATE/"paused").exists()
    def verify(d):
        rows = pool_once(rid, root_for(rid), d)
        driver(rid, d)
        reg = ROOT / ("correct_" + rid) / "workers.tsv"
        need(watcher.verify_registry(reg, set(rows)), "registry read incomplete")
    wait(verify, end)
    print("watcher verified", rid)


def main(op, *args):
    end = time.monotonic() + 75
    if op == "prebind":
        rid, cutoff = args
        assert rid.startswith("g1wd_")
        if cutoff:
            end = min(end, float(cutoff))
        def available(d):
            assert not readcmd(d, "ss", "-Hlnt", "sport = :18277").strip(), "unexpected listener"
            key = "rlsplit_correct_" + rid + ":expected_workers"
            count = readcmd(d, "redis-cli", "--raw", "EXISTS", key).strip()
            need(count.isdigit(), "Redis not ready")
            assert count == b"0", "occupied namespace"
        wait(available, end)
    elif op == "api":
        pid, rid, root, cutoff = args
        if cutoff:
            end = min(end, float(cutoff))
        wait(lambda d: api_ready(pid, rid, P(root), d), end)
    elif op == "drain":
        rid, path = args
        inv = list(map(json.loads, P(path).read_text().splitlines()))
        wait(lambda d: drain_once(rid, inv, d), time.monotonic()+180, streak=2)
        print("DRAIN PASS", rid, inv[0]["pid"], flush=True)
    elif op in ("released", "exited"):
        assert args and all(p.isdecimal() for p in args)
        lock = TRAIN_LOCK if op == "exited" else PORT_LOCK
        wait(lambda d: gone(args, lock, d), time.monotonic()+180)
    elif op == "idle":
        wait(lambda d: gpu(d, idle=True), end)
    elif op == "trainer":
        rid, root = args
        assert rid.startswith("g1wd_") and P(root) in (V2, V3)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU
        wait(lambda d: trainer_ready(rid, P(root), d), end)
    elif op == "preflight":
        rid, step = args
        manifest(rid, int(step))  # exactly once
        wait(lambda d: trainer_ready(rid, root_for(rid), d, before=True), time.monotonic()+75)
    elif op == "installed":
        installed(args[0], min(end, float(args[1])))
    elif op == "watch-free":
        watch = P.home()/".local/state/drkernel-gpu1-watchdog/watchdog.lock"
        wait(lambda _: release(watch), end)
    elif op == "driver":
        rid, = args
        assert rid in (R4, V7, R7)
        wait(lambda d: driver(rid, d), time.monotonic()+120)
    else:
        raise SystemExit("unknown observation")


if __name__ == "__main__":
    main(*sys.argv[1:])
