"""Client-observed latency and throughput, raw requests and synchronized energy.

Legacy itl_s/per_agent_tok_s fields describe content chunks, not exact tokens.
Finite request pools include startup and drain effects; TTFT includes queueing.
"""

from __future__ import annotations

import asyncio
import json
import hashlib
import itertools
import math
import random
from pathlib import Path
import statistics
import time
from contextlib import nullcontext

from .telemetry import PowerMonitor
from .gsmm import power_record, measure_reference, adjusted_energy, scope_energy_fields
from .results import read_records


def make_workload(prompt_tokens=2000, max_output_tokens=None, temperature=0.0,
                  chat_template_kwargs=None):
    """Build the settings dictionary used by requests and saved results.

    `chat_template_kwargs` (e.g. ``{"enable_thinking": False}``) is sent with
    every chat request; both llama-server and vLLM pass it to the model's chat
    template. Omitted when unset so earlier results keep their config IDs.
    """
    if max_output_tokens is not None and (not isinstance(max_output_tokens, int) or
                                          isinstance(max_output_tokens, bool) or max_output_tokens <= 0):
        raise ValueError("max_output_tokens must be a positive integer or null")
    wl = dict(prompt_tokens=prompt_tokens, max_output_tokens=max_output_tokens,
              output_limit_policy="explicit_cap_or_eos_or_context" if max_output_tokens is not None else "eos_or_context",
              temperature=temperature)
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be a mapping")
        wl["chat_template_kwargs"] = dict(chat_template_kwargs)
    return wl


def trial_questions(n_questions: int, per_trial: int, seed: int, trial: int) -> list[int]:
    """Seeded random question indices for one trial.

    Every deployment and concurrency level gets the same questions for the same
    trial number, so comparisons stay paired. Trials take consecutive slices of
    one seeded permutation: 30 trials x 3 questions cover 90 distinct questions
    of 100 before the permutation wraps.
    """
    if n_questions < 1 or per_trial < 1:
        raise ValueError('need at least one question and one question per trial')
    order = list(range(n_questions))
    random.Random(seed).shuffle(order)
    return [order[(trial * per_trial + j) % n_questions] for j in range(per_trial)]


def agent_request_ids(questions: list[int], n_questions: int, agent: int, order_seed: str) -> list[int]:
    """Request ids for one agent: every trial question once, in the agent's own
    seeded random order. `request_id % n_questions` is the question index (the
    contract `make_prompt` and quality scoring rely on); the quotient keeps ids
    unique within the trial."""
    order = list(questions)
    random.Random(f'{order_seed}/agent{agent}').shuffle(order)
    k = len(questions)
    return [index + n_questions * (agent * k + j) for j, index in enumerate(order)]


def make_prompt(workload, seed):
    """Approximate the requested length using the Qwen3 filler calibration."""
    if workload.get("prompts"):
        return workload["prompts"][seed % len(workload["prompts"])]["prompt"]
    # A distinct prefix prevents accidental prefix-cache hits between requests.
    head = f"[request {seed:06d}] "
    repeats = max(round(max(workload["prompt_tokens"] - 18, 0) / 10.0), 1)
    filler = "The quick brown fox jumps over the lazy dog. " * repeats
    return head + filler + "\n\nSummarize the text above in one paragraph."


def request_result(ok, request_id=0, input_tokens=None, token_count_source="chunks",
                   ttft_s=None, latency_s=None, output_tokens=0, itls_s=None, error=None, finish_reason=None,
                   raw_answer='', raw_reasoning=''):
    """Return a request record with consistent defaults, including on failure."""
    return dict(ok=ok, request_id=request_id, input_tokens=input_tokens,
                token_count_source=token_count_source, ttft_s=ttft_s,
                latency_s=latency_s, output_tokens=output_tokens,
                itls_s=[] if itls_s is None else itls_s, error=error,
                finish_reason=finish_reason, raw_answer=raw_answer, raw_reasoning=raw_reasoning)


async def _one_request(client, model: str, wl: dict, seed: int, *, timed=False) -> dict:
    t0 = time.perf_counter()
    ttft: float | None = None
    last = t0
    itls: list[float] = []
    n = 0
    finish_reason = None
    content_parts, reasoning_parts = [], []
    token_events = []
    try:
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": make_prompt(wl, seed)}],
            temperature=wl["temperature"],
            stream=True,
        )
        if wl.get("max_output_tokens") is not None:
            kwargs["max_tokens"] = wl["max_output_tokens"]
        if wl.get("chat_template_kwargs"):
            kwargs["extra_body"] = {"chat_template_kwargs": wl["chat_template_kwargs"]}
        if timed:
            # One logprob entry per generated token, even when a stream chunk
            # bundles tokens. Never substitute chunk counts for window tokens.
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 0
        try:
            # Server-reported token counts are authoritative; llama-server has
            # not always accepted this option, so degrade to counting chunks
            # rather than failing the request.
            stream = await client.chat.completions.create(
                **kwargs, stream_options={"include_usage": True}
            )
        except Exception as exc:
            if getattr(exc, "status_code", None) not in (400, 422) or "stream_options" not in str(exc):
                raise
            stream = await client.chat.completions.create(**kwargs)
        usage_tokens = None
        input_tokens = None
        async for chunk in stream:
            received_at = time.perf_counter() if timed else None
            if getattr(chunk, "usage", None) is not None:
                usage_tokens = chunk.usage.completion_tokens
                input_tokens = getattr(chunk.usage, "prompt_tokens", None)
            if not chunk.choices:
                continue
            if timed:
                logprobs = getattr(chunk.choices[0], 'logprobs', None)
                entries = getattr(logprobs, 'content', None) or []
                if entries:
                    token_events.append((received_at, len(entries)))
            finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
            delta = chunk.choices[0].delta
            reasoning = (getattr(delta, 'reasoning', None) or
                         getattr(delta, 'reasoning_content', None)) if delta else None
            if isinstance(reasoning, str) and reasoning:
                reasoning_parts.append(reasoning)
            else:
                reasoning = None
            text = delta.content if delta else None
            if text:
                content_parts.append(text)
            # A server-side reasoning parser (Gemma 4 on vLLM) streams the
            # reasoning outside `content`; it is still generated output, so
            # TTFT and ITL count it exactly as when reasoning arrives as content.
            if not (text or reasoning):
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            else:
                itls.append(now - last)
            last = now
            n += 1
        total = time.perf_counter() - t0
        result = request_result(
            ok=n > 0 and (usage_tokens is None or usage_tokens > 0),
            request_id=seed, input_tokens=input_tokens,
            token_count_source="server" if usage_tokens is not None else "chunks",
            ttft_s=ttft,
            latency_s=total,
            # Prefer server-reported usage; chunk count is a fallback and can
            # differ when a chunk carries multiple tokens.
            output_tokens=usage_tokens if usage_tokens is not None else n,
            itls_s=itls, finish_reason=finish_reason,
            raw_answer=''.join(content_parts), raw_reasoning=''.join(reasoning_parts),
        )
        if timed:
            result.update(token_events=token_events,
                          window_token_counts_exact=usage_tokens is not None and
                          sum(count for _, count in token_events) == usage_tokens)
        return result
    except Exception as e:
        return request_result(ok=False, request_id=seed, error=f"{type(e).__name__}: {e}",
            latency_s=time.perf_counter() - t0, finish_reason=finish_reason,
            raw_answer=''.join(content_parts), raw_reasoning=''.join(reasoning_parts))


async def run_concurrency_level(
    base_url: str,
    model: str,
    concurrency: int,
    wl: dict,
    requests_per_agent: int = 3,
    api_key: str = "EMPTY",
    monitor_gpu: bool = True,
    warmup_requests: int = 0,
    idle_seconds: float = 0,
    telemetry_interval: float = .1,
    system_baseline: dict | None = None,
    reference_path: str | None = None,
    request_offset: int = 0,
    duration_seconds: float = 0,
    load_warmup_seconds: float = 30,
    full_dataset: bool = False,
    questions: list[int] | None = None,
    order_seed: str = '',
) -> dict:
    """Run a closed-loop request pool, optionally for a fixed measurement window.

    With `questions` (shared-question trials), every agent asks each listed
    question once, in its own seeded random order: `concurrency x len(questions)`
    requests, identical question set at every concurrency level.

    Timed trials refill throughout load warmup and measurement, then drain
    outside the window. Streaming logprob token counts must match final usage.
    Full-dataset trials always start at zero, answer every question once and
    measure until the final answer completes, including drain.
    `request_offset` rotates the starting point in the prompt/QA dataset.
    """
    from openai import AsyncOpenAI

    if concurrency < 1 or requests_per_agent < 1:
        raise ValueError('concurrency and requests_per_agent must be positive')
    if any(not math.isfinite(x) or x < 0 for x in (duration_seconds, load_warmup_seconds)):
        raise ValueError('duration and load warmup must be finite and nonnegative')
    if full_dataset and (duration_seconds or not wl.get('prompts')):
        raise ValueError('full_dataset requires a prompt dataset and finite trials')
    if questions is not None and (not questions or duration_seconds or full_dataset or not wl.get('prompts')):
        raise ValueError('shared questions require a prompt dataset, finite trials and no full_dataset')
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=600.0, max_retries=0)
    for seed in range(warmup_requests):
        warmup = await _one_request(client, model, wl, -seed - 1)
        if not warmup["ok"]:
            await client.close()
            raise RuntimeError(f"Warmup failed: {warmup['error']}")
    total_requests = len(wl['prompts']) if full_dataset else concurrency * requests_per_agent
    if full_dataset:
        request_offset = 0
    counter = (itertools.count(request_offset) if duration_seconds else
               iter(range(request_offset, request_offset + total_requests)))
    agent_ids = ([iter(agent_request_ids(questions, len(wl['prompts']), a, order_seed))
                  for a in range(concurrency)] if questions is not None else None)
    lock = asyncio.Lock()
    results: list[dict] = []
    intervals = []
    stop = False

    async def agent(own=None) -> None:
        """One simulated agent: issues requests back-to-back, keeping exactly
        one in flight, so `concurrency` is the true in-flight request count.
        `own` is the agent's private request list (shared-question trials)."""
        while True:
            if stop:
                return
            async with lock:
                seed = next(own if own is not None else counter, None)
            if seed is None:
                return
            if duration_seconds:
                started = time.perf_counter()
                result = await _one_request(client, model, wl, seed, timed=True)
                ended = time.perf_counter()
                intervals.append((started, ended))
                result.update(started_at=started, ended_at=ended)
            else:
                result = await _one_request(client, model, wl, seed)
            results.append(result)
            if duration_seconds and not result['ok']:
                # Avoid a hot retry loop when the server rejects logprobs or
                # has failed. The caller receives an invalid trial to inspect.
                await asyncio.sleep(.1)

    power = (PowerMonitor() if telemetry_interval == .1 else
             PowerMonitor(interval=telemetry_interval)) if monitor_gpu else None
    idle = None
    try:
        if idle_seconds:
            if not monitor_gpu:
                raise ValueError("Idle measurement requires power monitoring")
            idle = await measure_reference('server_idle', idle_seconds, telemetry_interval)
            if reference_path:
                with open(reference_path, 'a') as f:
                    f.write(json.dumps(dict(idle, model=model)) + '\n')
        tasks = []
        try:
            with power if power else nullcontext():
                if duration_seconds:
                    tasks = [asyncio.create_task(agent()) for _ in range(concurrency)]
                    await asyncio.sleep(load_warmup_seconds)
                    t0 = time.perf_counter()
                    await asyncio.sleep(duration_seconds)
                    t1 = time.perf_counter()
                    stop = True
                else:
                    t0 = time.perf_counter()
                    await asyncio.gather(*(agent(agent_ids[a] if agent_ids else None)
                                           for a in range(concurrency)))
                    t1 = time.perf_counter()
                wall_s = t1 - t0
            # Keep full answers for QA and validate token accounting, but drain
            # after the measured energy/throughput window has closed.
            await asyncio.gather(*tasks)
        finally:
            stop = True
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await client.close()

    all_results = results
    active_seconds = (sum(max(0, min(b, t1) - max(a, t0)) for a, b in intervals) if duration_seconds
                      else sum(r.get('latency_s') or 0 for r in results))
    effective = active_seconds / wall_s if wall_s else 0
    window_exact = True
    if duration_seconds:
        results = [r for r in all_results if r['started_at'] < t1 and r['ended_at'] > t0]
        window_exact = bool(results) and all(r.get('window_token_counts_exact', False) for r in results)
        window_tokens = sum(count for r in results for timestamp, count in r.get('token_events', [])
                            if t0 <= timestamp < t1)
    ok = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    out_tokens = window_tokens if duration_seconds else sum(r["output_tokens"] for r in ok)
    all_itls = [x for r in ok for x in r["itls_s"]]
    user_rates = [r["output_tokens"] / r["latency_s"] for r in ok
                  if r["token_count_source"] == "server" and r["latency_s"] > 0]
    for r in results:
        r["user_output_tok_s"] = (r["output_tokens"] / r["latency_s"]
            if r["ok"] and r["token_count_source"] == "server" and r["latency_s"] > 0 else None)

    record = {
        "input_tokens": sum(r["input_tokens"] for r in ok) if not duration_seconds and ok and all(r["input_tokens"] is not None for r in ok) else None,
        "latency_definition": "client request including queueing; ITL legacy fields measure content chunks",
        "schema_version": 2,
        "request_results": [dict(r, chunk_latencies_s=r["itls_s"]) for r in results],
        "token_counts_exact": window_exact and all(r["token_count_source"] == "server" for r in ok) and bool(ok),
        "effective_concurrency": effective,
        "concurrency_occupancy": effective / concurrency,
        "duration_seconds": duration_seconds,
        "load_warmup_seconds": load_warmup_seconds if duration_seconds else 0,
        "measurement_mode": ('fixed_duration_logprobs_v1' if duration_seconds else
                             'full_dataset_v1' if full_dataset else
                             'shared_questions_v1' if questions is not None else 'finite_pool'),
        "question_order": ('dataset_order' if full_dataset else
                           'per_agent_seeded_shuffle_v1' if questions is not None else 'request_id_modulo_dataset'),
        "trial_questions": ([wl['prompts'][i].get('id', i) for i in questions]
                            if questions is not None else None),
        "latency_s_p95": _pct([r["latency_s"] for r in ok if r["latency_s"] is not None], 95) if ok else None,
        "chunk_latency_s_mean": _mean(all_itls) if all_itls else None,
        "chunk_latency_s_p95": _pct(all_itls, 95) if all_itls else None,
        "concurrency": concurrency,
        "requests": len(results),
        "length_limited_requests": sum(r.get("finish_reason") == "length" for r in results),
        "failed": len(failed),
        "wall_s": round(wall_s, 3),
        "measurement_start": t0,
        "measurement_end": t1,
        "output_tokens": out_tokens,
        # System-level: rises with concurrency until the GPU saturates.
        "output_tok_s": round(out_tokens / wall_s, 2) if wall_s else 0.0,
        # Per-request delivered tokens/s includes prefill and queueing. Never
        # substitute stream-chunk counts or aggregate throughput / concurrency.
        "user_output_tok_s_mean": statistics.fmean(user_rates) if user_rates else None,
        "user_output_tok_s_p50": _pct(user_rates, 50) if user_rates else None,
        "user_output_tok_s_p05": _pct(user_rates, 5) if user_rates else None,
        # Per-agent experience: degrades with concurrency.
        "ttft_s_mean": _r(_mean([r["ttft_s"] for r in ok if r["ttft_s"]])),
        "ttft_s_p95": _r(_pct([r["ttft_s"] for r in ok if r["ttft_s"]], 95)),
        "itl_s_mean": _r(_mean(all_itls), 5),
        "itl_s_p95": _r(_pct(all_itls, 95), 5),
        "per_agent_tok_s": _r(1.0 / _mean(all_itls)) if all_itls else None,
        "latency_s_mean": _r(_mean([r["latency_s"] for r in ok if r["latency_s"]])),
        "workload": dict(wl),
    }
    if duration_seconds:
        record['window_token_accounting'] = 'client_receive_time_logprob_entries_validated_against_usage'
        record['request_metrics_population'] = 'full requests overlapping window; includes drain for latency and QA'
        record['drain_s'] = max(0, time.perf_counter() - t1)
        # Do not publish partial counts as valid throughput.
        if not record['token_counts_exact']:
            record['output_tok_s'] = 0.0
            record['token_accounting_error'] = 'Streaming token logprobs missing or disagree with final server usage'
    if power:
        record.update(power_record(power, t0, t1))
        record['scenario'] = 'generation_load'
        record['gsmm_references'] = {
            name: {k: v for k, v in reference.items() if k != 'power_samples'} if reference else None
            for name, reference in [('system_baseline', system_baseline), ('server_idle', idle)]}
        record['gsmm_reference_artifact'] = reference_path
        # Without an artifact file, retain raw references in the returned record.
        if not reference_path:
            record['gsmm_references'] = dict(system_baseline=system_baseline, server_idle=idle)
        for name, reference in [('system_baseline', system_baseline), ('server_idle', idle)]:
            adjusted = adjusted_energy(record, reference, name)
            record[name + '_adjustment'] = adjusted
            record[name + '_adjusted_energy_j'] = adjusted['energy_j']
            record[name + '_adjusted_joules_per_output_token'] = adjusted['joules_per_output_token']
        energy = record.get("run_energy_j")
        record["joules_per_output_token"] = (energy / out_tokens if energy is not None
            and out_tokens and record["token_counts_exact"] and not failed else None)
        if 'spbm' in record:
            record.update(scope_energy_fields(
                record, dict(system_baseline=system_baseline, server_idle=idle),
                record["token_counts_exact"] and not failed))
    if power and power.scope == "nvml_device":
        record["gpu"] = power.summary()
        if power.errors:
            record["gpu_error"] = "; ".join(sorted(set(power.errors)))
    if failed:
        record["first_error"] = failed[0]["error"]
    if wl.get('evaluation_mode') == 'measured_qa':
        # Both the power monitor and request timer have stopped. Scoring does
        # not add model calls or enter the generation energy window.
        from .quality import score_measured_requests
        record['quality'] = score_measured_requests(record['request_results'], wl)
        record['qa_score'] = record['quality']['score']
        record['qa_exact_match'] = record['quality']['metrics']['exact_match']
        record['qa_bleu'] = record['quality']['metrics']['bleu']['score']
        record['qa_incomplete_reasoning'] = record['quality']['incomplete_reasoning']
    return record


def _mean(xs: list) -> float:
    return statistics.fmean(xs) if xs else 0.0


def _pct(xs: list, p: int) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


def stable_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:20]


async def sweep(base_url, model, concurrency_levels, wl, label, out_path=None,
                requests_per_agent=3, metadata=None, repeats=1, warmup_requests=0,
                seed=0, resume=False, workloads=None, idle_seconds=0,
                telemetry_interval=.1, system_baseline=None, reference_path=None,
                warmup_trials=0, duration_seconds=0, load_warmup_seconds=30,
                full_dataset=False, shared_questions=False):
    """Run every (workload, concurrency, trial) job once, in seeded random order.

    `shared_questions`: each trial draws `requests_per_agent` seeded random
    questions (see `trial_questions`) and every agent asks all of them in its
    own random order, at every concurrency level.

    `warmup_trials` full trials are run and discarded before the first measured
    trial on this server, using the first pending job's workload and concurrency.
    The pilot showed the first trial after each server start running ~2x faster
    than later ones, which biased whichever cell the seed placed first.
    """
    if warmup_trials < 0:
        raise ValueError("warmup_trials must be nonnegative")
    if shared_questions and (full_dataset or duration_seconds or
                             any(not w.get('prompts') for w in (workloads or [wl]))):
        raise ValueError("shared_questions requires a prompt dataset, finite trials and no full_dataset")
    metadata = metadata or {}

    def question_kwargs(w, trial):
        if not shared_questions:
            return {}
        return dict(questions=trial_questions(len(w['prompts']), requests_per_agent, seed, trial),
                    order_seed=f'{seed}/{trial}')
    completed = set()
    if resume and out_path and Path(out_path).exists():
        for row in read_records(out_path, repair=True):
            if (not row.get("failed") and not row.get("unexpected_thermal_throttling")
                and not row.get("throttled") and row.get("energy_valid")
                and row.get("token_counts_exact") and row.get("output_tok_s", 0) > 0):
                completed.add(row.get("trial_id"))
    jobs = [(w, c, trial) for w in (workloads or [wl])
            for c in concurrency_levels for trial in range(repeats)]
    random.Random(seed).shuffle(jobs)

    def ids(w, c, trial):
        identity = {k: v for k, v in metadata.items()
                    if k not in ("hardware", "kv_ceiling_agents", "quality", "environment", "session_observations")}
        hardware = metadata.get("hardware", {})
        identity["device"] = {k: hardware.get(k) for k in ("name", "total_mib", "compute_cap")}
        identity.update(model=model, label=label, workload=dict(w), concurrency=c,
                        requests_per_agent=requests_per_agent, warmup_requests=warmup_requests, seed=seed)
        identity['measurement_protocol'] = dict(idle_seconds=idle_seconds,
            baseline_seconds=system_baseline.get('requested_duration_s', 0) if system_baseline else 0,
            telemetry_interval_s=telemetry_interval, energy_basis='gross',
            adjustment_method='reference_mean_power_times_duration_v1')
        if warmup_trials:  # Omitted when 0 so earlier results keep their trial IDs.
            identity['measurement_protocol']['warmup_trials'] = warmup_trials
        if duration_seconds:
            identity['measurement_protocol'].update(mode='fixed_duration_logprobs_v1',
                duration_seconds=duration_seconds, load_warmup_seconds=load_warmup_seconds)
        if full_dataset:
            identity['measurement_protocol'].update(mode='full_dataset_v1',
                question_order='dataset_order', request_offset=0)
        if shared_questions:
            identity['measurement_protocol'].update(mode='shared_questions_v1',
                question_sampling='seeded_permutation_slice_v1',
                question_order='per_agent_seeded_shuffle_v1', questions_per_trial=requests_per_agent)
        config_id = stable_id(identity)
        return identity, config_id, stable_id([config_id, trial])

    pending = [(w, c, trial) for w, c, trial in jobs if ids(w, c, trial)[2] not in completed]
    if pending and warmup_trials:
        w, c, _ = pending[0]
        for i in range(warmup_trials):
            # Unmeasured and unrecorded. Request ids sit past every measured
            # trial's range so the discarded trial never reuses their prompts.
            discarded = await run_concurrency_level(base_url, model, c, w, requests_per_agent,
                                                    monitor_gpu=False, warmup_requests=warmup_requests,
                                                    request_offset=(repeats + i) * c * requests_per_agent,
                                                    # Trial index past the measured ones: next questions in the permutation.
                                                    **question_kwargs(w, repeats + i))
            print(f"  {label} c={c} warmup trial {i + 1}/{warmup_trials} (discarded): "
                  f"{discarded['output_tok_s']} tok/s, {discarded['failed']} failed", flush=True)
    rows = []
    for w, c, trial in pending:
        identity, config_id, trial_id = ids(w, c, trial)
        row = await run_concurrency_level(base_url, model, c, w, requests_per_agent,
                                          warmup_requests=warmup_requests, idle_seconds=idle_seconds,
                                          telemetry_interval=telemetry_interval, system_baseline=system_baseline,
                                          reference_path=reference_path,
                                          request_offset=0 if full_dataset else trial * c * requests_per_agent,
                                          duration_seconds=duration_seconds,
                                          load_warmup_seconds=load_warmup_seconds,
                                          full_dataset=full_dataset,
                                          **question_kwargs(w, trial))
        row = dict(row)
        measured_quality = row.get('quality') if w.get('evaluation_mode') == 'measured_qa' else None
        row.update(metadata)
        if measured_quality is not None:
            row['quality'] = measured_quality
        row.update(label=label, model=model, config_id=config_id, trial_id=trial_id,
                   trial=trial, seed=seed, protocol=identity)
        rows.append(row)
        print(f"  {label} c={c} trial={trial}: {row['output_tok_s']} tok/s, "
              f"J/token={row.get('joules_per_output_token')}", flush=True)
        if out_path:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
    return rows
