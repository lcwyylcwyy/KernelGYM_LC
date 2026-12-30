"""Bound candidate feedback concurrency within one immutable-policy rollout wave."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4


class CandidateEvaluationResources:
    def __init__(self, concurrency):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="candidate-eval")
        self.inflight = 0


class CandidateEvaluationPipeline:
    def __init__(self, request_ids, *, policy_step, concurrency, trace_path,
                 shared_resources=None, prompt_uids=None):
        self.expected = set(request_ids)
        if len(self.expected) != len(request_ids) or not self.expected:
            raise ValueError("Candidate request IDs must be nonempty and unique")
        if not 1 <= concurrency <= len(request_ids):
            raise ValueError("Invalid candidate evaluation concurrency")
        self.policy_step = int(policy_step)
        self.wave_id = uuid4().hex
        self.owns_resources = shared_resources is None
        self.resources = shared_resources or CandidateEvaluationResources(concurrency)
        self.semaphore = self.resources.semaphore
        self.executor = self.resources.executor
        self.prompt_uids = dict(zip(request_ids, prompt_uids)) if prompt_uids is not None else {}
        if prompt_uids is not None and len(prompt_uids) != len(request_ids):
            raise ValueError("Prompt UID mapping length does not match candidate count")
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen = set()
        self.completed = set()
        self.inflight = 0
        self.closed = False
        self.emit("wave_start", candidates=len(request_ids), concurrency=concurrency)

    def emit(self, event, **fields):
        record = dict(event=event, policy_step=self.policy_step, wave_id=self.wave_id,
                      wall_time=time.time(), monotonic=time.monotonic(),
                      ready=len(self.seen), completed=len(self.completed),
                      inflight=self.inflight, shared_inflight=self.resources.inflight, **fields)
        with self.trace_path.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    async def evaluate(self, request_id, problem_uuid, response, operation):
        if self.closed or request_id not in self.expected or request_id in self.seen:
            raise ValueError("Closed pipeline, unknown request ID, or duplicate candidate")
        self.seen.add(request_id)
        identity = dict(request_id=request_id, problem_uuid=str(problem_uuid),
                        response_sha256=hashlib.sha256(response.encode()).hexdigest())
        if request_id in self.prompt_uids:
            identity["prompt_uid"] = str(self.prompt_uids[request_id])
        self.emit("candidate_ready", **identity)
        queued_at = time.monotonic()
        async with self.semaphore:
            self.inflight += 1
            self.resources.inflight += 1
            self.emit("evaluation_start", queue_seconds=time.monotonic() - queued_at, **identity)
            future = asyncio.get_running_loop().run_in_executor(self.executor, operation)
            try:
                result = await asyncio.shield(future)
                state = result.get("env_state") or {}
                self.completed.add(request_id)
                self.emit("evaluation_finish", status=state.get("status"),
                          compiled=state.get("compiled"), runnable=state.get("runnable"),
                          correct=state.get("correctness"), decoy=state.get("decoy_kernel"),
                          **identity)
                return result
            except asyncio.CancelledError:
                # Cancellation must not let an optimizer update overtake a live evaluator.
                await asyncio.shield(future)
                self.emit("evaluation_cancelled_after_drain", **identity)
                raise
            except Exception as error:
                self.emit("evaluation_error", error=repr(error), **identity)
                raise
            finally:
                self.inflight -= 1
                self.resources.inflight -= 1

    async def close(self):
        self.closed = True
        if self.owns_resources:
            await asyncio.get_running_loop().run_in_executor(None, self.executor.shutdown, True)
        if self.inflight:
            raise RuntimeError("Cannot close a pipeline with live candidate evaluators")
        self.emit("wave_drained", unevaluated=len(self.expected - self.seen))


async def gather_candidate_wave(tasks, pipeline):
    try:
        return await asyncio.gather(*tasks)
    finally:
        # Preserve gather's input order; never select the fastest completed candidates.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await pipeline.close()
