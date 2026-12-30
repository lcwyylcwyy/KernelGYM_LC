"""Independent per-prompt16+16 collection with fixed on-policy update slots."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass


@dataclass
class StagedPromptResult:
    prompt: object
    output: object
    accepted: bool
    candidates: int
    attempts: int
    stats: dict


def collect_staged_prompts(initial, *, capacity, fetch_next, generate, inspect,
                           concat, defer, emit, schedule=(16, 16), review_next=None):
    if capacity < 1 or len(initial) > capacity:
        raise ValueError('Invalid staged collection capacity')
    if tuple(schedule) != (16, 16):
        raise ValueError('Expected 16+16')

    def explore(prompt, slot):
        output = None
        cumulative = 0
        stats = {}
        review = "review_index" in prompt
        for attempt, count in enumerate(schedule[:1] if review else schedule, 1):
            emit('submit', prompt, slot=slot, attempt=attempt, candidates=count)
            candidate = generate(prompt, count, attempt)
            output = concat(output, candidate)
            cumulative += count
            accepted, stats = inspect(output, prompt, cumulative)
            if review:
                accepted = bool(accepted and stats["output_samples"] == 16 and not stats["masked_samples"]
                                and 1 <= stats["clean_correct_samples"] <= 11)
            emit('inspected', prompt, slot=slot, attempt=attempt,
                 candidates=cumulative, accepted=accepted, stats=stats)
            if (attempt == 1 and stats.get('clean_correct_samples') == 16
                    and stats.get('output_samples') == 16 and stats.get('masked_samples') == 0):
                emit('discard_all_clean', prompt, slot=slot, attempt=1, candidates=16)
                return StagedPromptResult(prompt, output, False, cumulative, attempt, stats)
            if accepted:
                return StagedPromptResult(prompt, output, True, cumulative, attempt, stats)
        return StagedPromptResult(prompt, output, False, cumulative, attempt, stats)

    retained = {}
    pending = {}
    totals = dict(prompts=0, admitted=0, archived=0, candidates=0,
                  accepted_at16=0, accepted_at32=0, attempts=0)
    exhausted = False
    totals.update(discard_all_clean=0, review_proposed=0, review_admitted=0)
    with ThreadPoolExecutor(max_workers=capacity, thread_name_prefix='staged-prompt') as pool:
        def submit(prompt, slot):
            if "review_index" in prompt:
                assert slot==3 and totals['review_proposed']<6
                totals['review_proposed']+=1
            totals['prompts'] += 1
            pending[pool.submit(explore, prompt, slot)] = slot

        def next_slot(slot):
            if slot==3 and review_next:
                prompt=review_next()
                if prompt is not None:return prompt
            return fetch_next()

        for slot in range(capacity):
            prompt = initial[slot] if slot < len(initial) else next_slot(slot)
            if prompt is None:
                exhausted = True
                break
            submit(prompt, slot)
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Each slot must find a qualified group; never drop a slow slot for a fast one.
                for future in sorted(done, key=lambda f: pending[f]):
                    slot = pending.pop(future)
                    result = future.result()
                    totals['candidates'] += result.candidates
                    totals['attempts'] += result.attempts
                    if result.accepted:
                        totals['review_admitted']+=int("review_index" in result.prompt)
                        retained[slot] = result
                        totals['admitted'] += 1
                        totals[f'accepted_at{result.candidates}'] += 1
                    else:
                        if "review_index" in result.prompt:
                            totals['discard_all_clean']+=int(result.stats['clean_correct_samples']==16)
                        elif result.attempts == 1:
                            totals['discard_all_clean'] += 1
                        else:
                            defer(result.prompt)
                            totals['archived'] += 1
                        if not exhausted:
                            prompt = next_slot(slot)
                            if prompt is None:
                                exhausted = True
                            else:
                                submit(prompt, slot)
        finally:
            # ThreadPoolExecutor joins all active generation/evaluation RPCs before return/error.
            for future in pending:
                future.cancel()
    return [retained[slot] for slot in sorted(retained)], totals
