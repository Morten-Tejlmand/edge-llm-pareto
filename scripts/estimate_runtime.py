#!/usr/bin/env python3
"""Extrapolate the full study's run time from a short run with the study's settings.

A trial's *cycle* is the time from its measurement start to the next trial's
on the same server: the trial itself plus the warmup request and idle window
before the next one. Everything else in the session (setup, server starts,
system baselines, likelihood passes, discarded warmup trials) is *fixed
overhead*: it does not grow with the number of trials, so it carries over to
the full study unchanged.

    full study = fixed overhead + sum over configurations of mean cycle x trials

`--session-start/--session-end` are time.monotonic() readings taken around the
run (spark_run.sh records them); they are on the same clock as the trials'
measurement_start, so rows from an earlier, resumed session are excluded from
the overhead calculation.
"""
import argparse
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def load_rows(paths):
    rows = []
    for path in paths:
        for line in open(path):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('scenario') == 'generation_load' and not row.get('skipped'):
                row['_file'] = str(path)
                rows.append(row)
    return rows


def add_cycles(rows, idle_seconds=30.0):
    """Set row['_cycle']: start-to-next-start on the same server (same file and label)."""
    by_server = defaultdict(list)
    for row in rows:
        by_server[(row['_file'], row['label'])].append(row)
    pre = []  # time from a trial's end to the next trial's start (warmup request + idle)
    for group in by_server.values():
        group.sort(key=lambda r: r['measurement_start'])
        for row, nxt in zip(group, group[1:]):
            row['_cycle'] = nxt['measurement_start'] - row['measurement_start']
            pre.append(nxt['measurement_start'] - row['measurement_end'])
    typical_pre = st.median(pre) if pre else idle_seconds
    for group in by_server.values():
        group[-1]['_cycle'] = group[-1]['wall_s'] + typical_pre
    return typical_pre


def fmt_h(seconds):
    return f'{seconds / 3600:6.1f} h'


def estimate(rows, *, trials, session=None, concurrency=None):
    configs = defaultdict(list)
    for row in rows:
        configs[(row['base_model'], row['engine'], row['label'], row['concurrency'])].append(row)
    if concurrency:
        configs = {k: v for k, v in configs.items() if k[3] in concurrency}
    generation = sum(st.mean(r['_cycle'] for r in v) for v in configs.values()) * trials
    overhead = None
    if session:
        start, end = session
        in_session = [r for r in rows if start <= r['measurement_start'] <= end]
        overhead = (end - start) - sum(r['_cycle'] for r in in_session)
    return dict(configurations=len(configs), generation_s=generation, overhead_s=overhead,
                total_s=generation + (overhead or 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', help='results directory of the short run')
    ap.add_argument('--trials', type=int, default=30, help='trials per configuration in the full study')
    ap.add_argument('--session-start', type=float, help='time.monotonic() at the start of the run')
    ap.add_argument('--session-end', type=float, help='time.monotonic() at the end of the run')
    ap.add_argument('--output', help='write the estimate as JSON here')
    args = ap.parse_args()

    rows = load_rows(sorted(glob.glob(str(Path(args.results) / '*.jsonl'))))
    if not rows:
        raise SystemExit(f'No measured trials in {args.results}')
    typical_pre = add_cycles(rows)
    session = (args.session_start, args.session_end) if args.session_start and args.session_end else None

    configs = defaultdict(list)
    for row in rows:
        configs[(row['base_model'], row['engine'], row['label'], row['concurrency'])].append(row)
    print(f"\nPer configuration (mean over {min(len(v) for v in configs.values())}-"
          f"{max(len(v) for v in configs.values())} trials; cycle = trial + warmup request + idle)")
    print(f"{'model':<32}{'engine':<10}{'rung':<17}{'c':>3}{'cycle s':>9}{'trial s':>9}"
          f"{'tok/answer':>11}{'max tok':>8}{'capped':>7}{'failed':>7}{'EM':>6}{'tok/s':>8}{'GPU mem GiB':>12}")
    per_model = defaultdict(float)
    for key in sorted(configs):
        v = configs[key]
        answers = [x['output_tokens'] for r in v for x in r['request_results'] if x.get('ok')]
        mem = max((r.get('gpu') or {}).get('system_used_mib_max') or (r.get('gpu') or {}).get('system_used_mib_mean') or 0
                  for r in v) / 1024
        cycle = st.mean(r['_cycle'] for r in v)
        per_model[key[0]] += cycle
        print(f"{key[0]:<32}{key[1]:<10}{key[2]:<17}{key[3]:>3}{cycle:>9.0f}{st.mean(r['wall_s'] for r in v):>9.0f}"
              f"{st.mean(answers) if answers else 0:>11.0f}{max(answers, default=0):>8}"
              f"{sum(r.get('length_limited_requests', 0) for r in v):>7}{sum(r.get('failed', 0) for r in v):>7}"
              f"{st.mean(r.get('qa_exact_match', 0) for r in v):>6.2f}{st.mean(r['output_tok_s'] for r in v):>8.1f}{mem:>12.1f}")

    print(f"\nTypical gap between trials (warmup request + idle window): {typical_pre:.0f} s")
    print(f"Generation time per model at {args.trials} trials:")
    for model, seconds in sorted(per_model.items()):
        print(f"  {model:<32}{fmt_h(seconds * args.trials)}")

    scenarios = []
    for trials in sorted({10, 20, args.trials}):
        for levels in (None, (1, 4, 16)):
            est = estimate(rows, trials=trials, session=session, concurrency=levels)
            est.update(trials=trials, concurrency='all' if levels is None else ','.join(map(str, levels)))
            scenarios.append(est)
    overhead = scenarios[0]['overhead_s']
    print('\nFull-study estimate' + ('' if overhead is not None else
          ' (generation only: no session times given, add server starts and likelihood passes)'))
    if overhead is not None:
        print(f"  fixed overhead measured in this run (setup, server starts, baselines, likelihood, warmup trials): {fmt_h(overhead)}")
    print(f"  {'trials':>6}  {'concurrency':<12}{'configs':>8}{'generation':>12}{'total':>10}{'days':>7}")
    for s in scenarios:
        print(f"  {s['trials']:>6}  {s['concurrency']:<12}{s['configurations']:>8}{fmt_h(s['generation_s']):>12}"
              f"{fmt_h(s['total_s']):>10}{s['total_s'] / 86400:>7.1f}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(dict(typical_gap_s=typical_pre, scenarios=scenarios,
            per_model_generation_s={m: s * args.trials for m, s in per_model.items()}), indent=2))
        print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
