"""Run-time extrapolation from a short run with the study's settings."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('estimate_runtime', ROOT / 'scripts/estimate_runtime.py')
est = importlib.util.module_from_spec(spec)
spec.loader.exec_module(est)


def row(label, c, start, wall, path='a.jsonl'):
    return dict(_file=path, base_model='m', engine='llama_cpp', label=label, concurrency=c,
                measurement_start=start, measurement_end=start + wall, wall_s=wall)


class EstimateRuntimeTests(unittest.TestCase):
    def test_cycles_overhead_and_extrapolation(self):
        # One server (label q4): c=1 trials of 60 s and c=16 trials of 200 s,
        # each followed by a 40 s gap (warmup request + idle window).
        rows, t = [], 1000.0
        for c, wall in ((1, 60), (1, 60), (16, 200), (16, 200)):
            rows.append(row('q4', c, t, wall))
            t += wall + 40
        self.assertEqual(est.add_cycles(rows), 40)
        self.assertEqual([r['_cycle'] for r in rows], [100, 100, 240, 240])
        # The session also held 500 s of setup/server start/likelihood before the trials.
        session = (500.0, t)
        result = est.estimate(rows, trials=30, session=session)
        self.assertEqual(result['configurations'], 2)
        self.assertAlmostEqual(result['overhead_s'], 500)
        self.assertAlmostEqual(result['generation_s'], (100 + 240) * 30)
        self.assertAlmostEqual(result['total_s'], 500 + 340 * 30)
        only_c1 = est.estimate(rows, trials=10, session=session, concurrency=(1,))
        self.assertEqual(only_c1['configurations'], 1)
        self.assertAlmostEqual(only_c1['generation_s'], 1000)

    def test_rows_from_an_earlier_resumed_session_are_not_overhead(self):
        rows = [row('q4', 1, 100.0, 60), row('q4', 1, 200.0, 60)]
        est.add_cycles(rows)
        result = est.estimate(rows, trials=30, session=(150.0, 400.0))
        # Only the second trial (cycle 60 + 40 typical gap) falls in the session.
        self.assertAlmostEqual(result['overhead_s'], 250 - 100)


if __name__ == '__main__':
    unittest.main()
