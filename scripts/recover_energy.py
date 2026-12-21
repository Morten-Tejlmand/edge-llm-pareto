#!/usr/bin/env python3
"""Recover energy for trials whose power telemetry has a short sampling gap.

The harness integrates power only where consecutive readings are at most five
sampling intervals apart and reports no energy unless the whole measurement
window is covered (energy.integrate). A single stall of the sampling loop
therefore empties a trial's energy even though readings exist on both sides.

Each generation trial keeps its raw `power_samples`, its measurement window and
its GSMM reference summaries, so the energy can be recomputed without a rerun:
power is linearly interpolated across a gap (the same trapezoid the integrator
uses between neighbouring readings). Only rows with `energy_valid` false are
touched, and only when every gap inside the window is at most --max-gap-s and
there are at most --max-gaps of them; anything else passes through unchanged.

Recovered rows are marked with `energy_imputed`, which records the bridged gaps,
the originally measured coverage, and how the bridged spbm rails compare with
the hardware's cumulative energy counters (`counter_over_integrated`), which are
not affected by sampling gaps. `energy_coverage` keeps the measured fraction.

Inputs are never overwritten: each file is written to --output-dir under the
same name, and sidecar files (.meta.json, .likelihood.json, .tokenizer.json,
scenarios/) are copied alongside so the output directory is a complete run.

    python scripts/recover_energy.py 'results/full/*.jsonl' --output-dir results/full-energy
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_llm_pareto import spbm as spbm_sensor  # noqa: E402
from edge_llm_pareto.energy import integrate  # noqa: E402
from edge_llm_pareto.gsmm import adjusted_energy, scope_energy_fields  # noqa: E402

METHOD = "linear_interpolation_across_sampling_gaps_v1"


def _nvml(s):
    return s.get("power_w")


def _rail(label):
    return lambda s: (s.get("spbm_power_w") or {}).get(label)


def window_gaps(samples, start, end, value, limit):
    """Gaps longer than `limit` between valid readings that overlap the window."""
    ts = sorted(s["t"] for s in samples for w in [value(s)]
                if w is not None and math.isfinite(w) and w >= 0)
    return [(a, b) for a, b in zip(ts, ts[1:]) if b - a > limit and b > start and a < end]


def recover_row(row: dict, max_gap_s: float, max_gaps: int) -> tuple[dict, str]:
    """Return (row, status); status is 'valid', 'recovered', 'not_recoverable: ...' or 'no_power'."""
    if row.get("energy_valid"):
        return row, "valid"
    samples = row.get("power_samples")
    start, end = row.get("measurement_start"), row.get("measurement_end")
    if not samples or start is None or end is None or end <= start:
        return row, "no_power"
    interval = (row.get("sensor_metadata") or {}).get("requested_interval_s") or 0.1
    limit = interval * 5
    gaps = window_gaps(samples, start, end, _nvml, limit)
    if len(gaps) > max_gaps:
        return row, f"not_recoverable: {len(gaps)} gaps"
    if any(b - a > max_gap_s for a, b in gaps):
        return row, f"not_recoverable: gap {max(b - a for a, b in gaps):.2f}s > {max_gap_s}s"

    bridged = integrate(samples, start, end, max_gap_s, _nvml)
    if not bridged["energy_valid"]:
        return row, "not_recoverable: window edges not bracketed by readings"

    spbm = row.get("spbm")
    new_rails = {}
    if spbm:
        for label, rail in (spbm.get("rails") or {}).items():
            if rail.get("valid"):
                new_rails[label] = rail
                continue
            r = integrate(samples, start, end, max_gap_s, _rail(label))
            if not r["energy_valid"]:
                return row, f"not_recoverable: spbm rail {label} not bracketed"
            new_rails[label] = dict(rail, energy_j=r["run_energy_j"], valid=True,
                                    mean_w=r["run_energy_j"] / (end - start))

    # Everything checks out: rewrite the derived energy fields.
    seconds = sum(min(b, end) - max(a, start) for a, b in gaps)
    imputed = dict(method=METHOD, max_gap_s=max_gap_s,
                   original_energy_coverage=row.get("energy_coverage"),
                   original_run_energy_j=row.get("run_energy_j"),
                   bridged_gaps=[dict(start=a, end=b, seconds=b - a) for a, b in gaps],
                   bridged_s=seconds, bridged_fraction=seconds / (end - start))
    row["run_energy_j"] = bridged["run_energy_j"]
    row["energy_valid"] = True

    tokens = row.get("output_tokens") or 0
    tokens_ok = bool(row.get("token_counts_exact")) and not row.get("failed") and tokens > 0
    row["joules_per_output_token"] = row["run_energy_j"] / tokens if tokens_ok else None

    references = row.get("gsmm_references") or {}
    for name in ("system_baseline", "server_idle"):
        adjusted = adjusted_energy(row, references.get(name), name)
        row[name + "_adjustment"] = adjusted
        row[name + "_adjusted_energy_j"] = adjusted["energy_j"]
        row[name + "_adjusted_joules_per_output_token"] = adjusted["joules_per_output_token"]

    if spbm:
        spbm["rails"] = new_rails
        for scope, label in spbm_sensor.SCOPES.items():
            row[f"{scope}_energy_j"] = (new_rails.get(label) or {}).get("energy_j")
        counters = spbm.get("counters") or {}

        def rail_j(label):
            return (new_rails.get(label) or {}).get("energy_j")

        nvml_j = row["run_energy_j"] if row.get("energy_scope") == "nvml_device" else None
        spbm["crosscheck"] = dict(
            spbm_gpu_over_nvml=spbm_sensor.ratio(rail_j("gpu"), nvml_j),
            **{f"{c}_counter_over_{r}_integrated": spbm_sensor.ratio(
                (counters.get(c) or {}).get("energy_j"), rail_j(r))
               for c, r in spbm_sensor.COUNTER_CHECKS.items()})
        imputed["counter_over_integrated"] = {
            r: spbm["crosscheck"][f"{c}_counter_over_{r}_integrated"]
            for c, r in spbm_sensor.COUNTER_CHECKS.items()}
        row.update(scope_energy_fields(row, references, tokens_ok))

    row["energy_imputed"] = imputed
    return row, "recovered"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_sidecars(src_dir: Path, out_dir: Path) -> None:
    for p in src_dir.iterdir():
        if p.suffix == ".jsonl":
            continue
        target = out_dir / p.name
        if p.is_dir() and p.name == "scenarios":
            shutil.copytree(p, target, dirs_exist_ok=True)
        elif p.is_file() and p.name.endswith((".meta.json", ".likelihood.json", ".tokenizer.json")):
            shutil.copy2(p, target)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="result .jsonl paths or globs")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-gap-s", type=float, default=30.0,
                    help="longest single gap that may be bridged (default 30 s)")
    ap.add_argument("--max-gaps", type=int, default=1,
                    help="most gaps per trial that may be bridged (default 1)")
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    paths = sorted({p for pat in args.results for p in glob.glob(pat)})
    if not paths:
        print("no result files found", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for src_dir in sorted({Path(p).parent for p in paths}):
        if src_dir.resolve() != out_dir.resolve():
            copy_sidecars(src_dir, out_dir)
    for path in paths:
        src = Path(path)
        dst = out_dir / src.name
        if dst.resolve() == src.resolve():
            print(f"refusing to overwrite {src}; choose another --output-dir", file=sys.stderr)
            return 1
        provenance = dict(path=str(src), sha256=sha256(src))
        counts = {}
        with open(src) as fin, open(dst, "w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row, status = recover_row(json.loads(line), args.max_gap_s, args.max_gaps)
                key = status.split(":")[0]
                counts[key] = counts.get(key, 0) + 1
                if status == "recovered":
                    row["energy_imputed"]["recovered_from"] = provenance
                if status not in ("valid", "no_power"):
                    imp = row.get("energy_imputed") or {}
                    log.append(dict(file=src.name, trial_id=row.get("trial_id"),
                                    config_id=row.get("config_id"), label=row.get("label"),
                                    concurrency=row.get("concurrency"), status=status,
                                    original_energy_coverage=imp.get("original_energy_coverage",
                                                                     row.get("energy_coverage")),
                                    bridged_s=imp.get("bridged_s"),
                                    bridged_fraction=imp.get("bridged_fraction"),
                                    counter_over_integrated=imp.get("counter_over_integrated")))
                fout.write(json.dumps(row) + "\n")
        print(f"{src.name}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    (out_dir / "energy-recovery.json").write_text(json.dumps(dict(
        method=METHOD, max_gap_s=args.max_gap_s, max_gaps=args.max_gaps,
        recovered=sum(r["status"] == "recovered" for r in log),
        not_recoverable=sum(r["status"] != "recovered" for r in log),
        trials=log), indent=2))
    print(f"log: {out_dir / 'energy-recovery.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
