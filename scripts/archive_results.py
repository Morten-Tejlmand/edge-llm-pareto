#!/usr/bin/env python3
"""Move result rows that are not from the full run into an archive folder.

A row belongs to the full run when its environment.captured_at_utc is at or after
--since (and, with --rev, its code_revision starts with that commit). Everything
else is moved, never deleted:

  * files with only full-run rows stay where they are;
  * files with no full-run rows move whole to --archive, together with their
    .meta.json and scenarios/ reference file;
  * mixed files (resumed across runs) are split: other rows go to a file of the
    same name in --archive, the full-run rows stay.

Without --apply it only prints what it would do.
"""
import argparse
import json
import shutil
from pathlib import Path


def is_full_run(row, since, rev):
    started = (row.get('environment') or {}).get('captured_at_utc') or ''
    return started >= since and (not rev or (row.get('code_revision') or '').startswith(rev))


def summary(rows):
    keys = sorted({((r.get('code_revision') or '?')[:7],
                    ((r.get('environment') or {}).get('captured_at_utc') or '?')[:16]) for r in rows})
    return ', '.join(f'rev={k} started={t}' for k, t in keys)


def move(path, archive, apply):
    if path.exists():
        target = archive / path.relative_to(path.parents[1] if path.parent.name == 'scenarios' else path.parent)
        print(f'    move {path} -> {target}')
        if apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results-dir', default='results')
    ap.add_argument('--since', required=True,
                    help='UTC start of the full run, e.g. 2026-12-05T08:00 (compared to captured_at_utc)')
    ap.add_argument('--rev', help='also require code_revision to start with this commit')
    ap.add_argument('--archive', help='default: <results-dir>/archive')
    ap.add_argument('--apply', action='store_true', help='actually move; default is a dry run')
    args = ap.parse_args()
    results = Path(args.results_dir)
    archive = Path(args.archive) if args.archive else results / 'archive'

    for path in sorted(results.glob('*.jsonl')):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        keep = [r for r in rows if is_full_run(r, args.since, args.rev)]
        other = [r for r in rows if not is_full_run(r, args.since, args.rev)]
        if not other:
            print(f'KEEP   {path.name} ({len(keep)} rows; {summary(keep)})')
            continue
        if not keep:
            print(f'MOVE   {path.name} ({len(other)} rows; {summary(other)})')
            move(path, archive, args.apply)
            move(path.with_suffix('.meta.json'), archive, args.apply)
            move(results / 'scenarios' / path.name, archive, args.apply)
            continue
        print(f'SPLIT  {path.name}: keep {len(keep)} ({summary(keep)}), '
              f'archive {len(other)} ({summary(other)})')
        if args.apply:
            target = archive / path.name
            if target.exists():
                raise SystemExit(f'{target} already exists; not overwriting')
            archive.mkdir(parents=True, exist_ok=True)
            target.write_text(''.join(json.dumps(r) + '\n' for r in other))
            path.write_text(''.join(json.dumps(r) + '\n' for r in keep))
    if not args.apply:
        print('\nDry run. Re-run with --apply to move.')


if __name__ == '__main__':
    main()
