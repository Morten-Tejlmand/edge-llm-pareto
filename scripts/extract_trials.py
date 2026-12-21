#!/usr/bin/env python3
"""Flatten sweep result files into one CSV row per trial (no raw samples or answers).

The full-run JSONL files are several GB because every trial carries its raw power
samples and answers. Plotting and exploratory analysis only need the per-trial
scalars, so this writes them once to a small CSV.

    python scripts/extract_trials.py 'results/full-energy/*.jsonl' --out results/full-energy/trials.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

SCALARS = (
    'base_model', 'engine', 'label', 'model', 'concurrency', 'trial', 'config_id', 'trial_id',
    'requests', 'failed', 'length_limited_requests', 'token_counts_exact', 'throttled',
    'unexpected_thermal_throttling', 'wall_s', 'output_tokens', 'input_tokens',
    'output_tok_s', 'user_output_tok_s_mean', 'user_output_tok_s_p05', 'per_agent_tok_s',
    'ttft_s_mean', 'ttft_s_p95', 'itl_s_mean', 'itl_s_p95', 'latency_s_mean', 'latency_s_p95',
    'effective_concurrency', 'concurrency_occupancy', 'kv_ceiling_agents', 'server_parallel',
    'energy_valid', 'energy_coverage', 'run_energy_j', 'system_energy_j', 'system_total_energy_j',
    'soc_energy_j', 'gpu_energy_j',
    'joules_per_output_token', 'joules_per_output_token_system', 'joules_per_output_token_soc',
    'joules_per_output_token_gpu',
    'system_baseline_adjusted_joules_per_output_token_system',
    'server_idle_adjusted_joules_per_output_token_system',
    'server_idle_adjusted_joules_per_output_token',
    'qa_score', 'qa_exact_match', 'qa_bleu', 'qa_incomplete_reasoning',
    'measurement_start', 'model_repo', 'quantization', 'dtype', 'context',
)


def flatten(row: dict) -> dict:
    out = {k: row.get(k) for k in SCALARS}
    out['energy_imputed'] = bool(row.get('energy_imputed'))
    out['bridged_s'] = (row.get('energy_imputed') or {}).get('bridged_s')
    out['started_utc'] = (row.get('environment') or {}).get('captured_at_utc')
    gpu = row.get('gpu') or {}
    for k in ('power_w_mean', 'power_w_max', 'sm_util_pct_mean', 'sm_clock_mhz_mean', 'system_used_mib_max'):
        out[f'gpu_{k}'] = gpu.get(k)
    spbm = row.get('spbm') or {}
    rails = spbm.get('rails') or {}
    for label in ('dc_input', 'gpu', 'soc_pkg', 'cpu_p'):
        out[f'mean_w_{label}'] = (rails.get(label) or {}).get('mean_w')
    temps = spbm.get('temperatures_c') or {}
    for label in ('gpu', 'soc', 'tj_max'):
        out[f'temp_max_{label}'] = (temps.get(label) or {}).get('max')
        out[f'temp_mean_{label}'] = (temps.get(label) or {}).get('mean')
    refs = row.get('gsmm_references') or {}
    for name in ('system_baseline', 'server_idle'):
        ref = refs.get(name) or {}
        out[f'{name}_power_w_nvml'] = ref.get('mean_power_w')
        out[f'{name}_power_w_system'] = (ref.get('spbm_mean_power_w') or {}).get('dc_input')
    reqs = [r for r in row.get('request_results') or [] if r.get('ok')]
    toks = [r.get('output_tokens') for r in reqs if isinstance(r.get('output_tokens'), (int, float))]
    out['answer_tokens_mean'] = sum(toks) / len(toks) if toks else None
    out['answer_tokens_max'] = max(toks) if toks else None
    out['finish_length'] = sum(r.get('finish_reason') == 'length' for r in reqs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    paths = sorted({p for pat in args.results for p in glob.glob(pat)})
    if not paths:
        print('no result files found', file=sys.stderr)
        return 1
    rows = []
    for path in paths:
        n = 0
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get('scenario') == 'generation_load' and not row.get('skipped'):
                        rows.append(flatten(row))
                        n += 1
        print(f'{Path(path).name}: {n} trials')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} trials -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
