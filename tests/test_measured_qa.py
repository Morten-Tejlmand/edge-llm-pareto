"""QA scoring uses the same responses as the concurrent energy/speed trials."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from edge_llm_pareto import analysis, bench, quality
from edge_llm_pareto.workloads import attach_qa
import test_llama_cpp


TASKS = [dict(id='paris', prompt='Capital of France?', answers=['Paris']),
         dict(id='rome', prompt='Capital of Italy?', answers=['Rome'])]


def workload(directory):
    path = Path(directory) / 'questions.jsonl'
    path.write_text('\n'.join(json.dumps(t) for t in TASKS))
    return path, attach_qa(bench.make_workload(), path)


class MeasuredQATests(unittest.TestCase):
    def test_dataset_validates_answers_and_preserves_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path, wl = workload(d)
            self.assertEqual(wl['evaluation_mode'], 'measured_qa')
            self.assertEqual(wl['qa_dataset_sha256'], wl['prompt_dataset_sha256'])
            self.assertEqual(bench.make_prompt(wl, 3), TASKS[1]['prompt'])
            path.write_text(json.dumps(dict(TASKS[0], answers=[])))
            with self.assertRaisesRegex(ValueError, 'accepted answers'):
                attach_qa(bench.make_workload(), path)

    def test_stream_retains_full_content_separate_reasoning_and_termination(self):
        async def chunks():
            for text, reasoning in [('', 'considering'), ('Pa', ''), ('ris', '')]:
                yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=text, reasoning=reasoning), finish_reason=None)])
            yield SimpleNamespace(usage=SimpleNamespace(completion_tokens=8, prompt_tokens=4),
                choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason='length')])
        client = Mock()
        client.chat.completions.create = AsyncMock(return_value=chunks())
        result = asyncio.run(bench._one_request(client, 'model', bench.make_workload(), 0))
        self.assertEqual(result['raw_answer'], 'Paris')
        self.assertEqual(result['raw_reasoning'], 'considering')
        self.assertEqual(result['finish_reason'], 'length')
        self.assertEqual(result['output_tokens'], 8)
        # Reasoning streamed outside `content` still starts the clock: TTFT is
        # the first generated token, and every chunk after it is an ITL sample.
        self.assertEqual(len(result['itls_s']), 2)

    def test_chat_template_kwargs_are_sent_and_only_recorded_when_set(self):
        async def chunks():
            yield SimpleNamespace(usage=SimpleNamespace(completion_tokens=1, prompt_tokens=4),
                choices=[SimpleNamespace(delta=SimpleNamespace(content='Paris'), finish_reason='stop')])
        self.assertNotIn('chat_template_kwargs', bench.make_workload())  # earlier config IDs unchanged
        wl = bench.make_workload(chat_template_kwargs={'enable_thinking': False})
        client = Mock()
        client.chat.completions.create = AsyncMock(side_effect=lambda **kw: chunks())
        asyncio.run(bench._one_request(client, 'model', wl, 0))
        sent = client.chat.completions.create.call_args.kwargs
        self.assertEqual(sent['extra_body'], {'chat_template_kwargs': {'enable_thinking': False}})
        client.chat.completions.create.reset_mock()
        asyncio.run(bench._one_request(client, 'model', bench.make_workload(), 0))
        self.assertNotIn('extra_body', client.chat.completions.create.call_args.kwargs)
        with self.assertRaises(ValueError):
            bench.make_workload(chat_template_kwargs='enable_thinking=false')

    def test_concurrent_repeats_failures_and_truncation_are_scored_after_monitor_stops(self):
        events = []
        class Power:
            samples = [dict(t=0, power_w=10), dict(t=4, power_w=10)]
            source, scope, errors, interval = 'fake', 'module', [], 1
            active = False
            def __enter__(self):
                self.active = True
                events.append('start')
                return self
            def __exit__(self, *args):
                self.active = False
                events.append('stop')
        power = Power()
        original = quality.score_measured_requests
        def score(*args):
            self.assertFalse(power.active)
            events.append('score')
            return original(*args)
        async def request(client, model, wl, seed):
            events.append('request')
            raw = {0:'Paris', 1:'Rome', 2:'partial', 3:'wrong', 4:'<think>unfinished', 5:'Rome'}.get(seed, 'warmup')
            return bench.request_result(seed != 2, request_id=seed, token_count_source='server',
                latency_s=1, ttft_s=.1, output_tokens=2 if seed != 2 else 0,
                raw_answer=raw, error='timeout' if seed == 2 else None,
                finish_reason='length' if seed == 4 else 'stop')
        client = Mock(close=AsyncMock())
        with tempfile.TemporaryDirectory() as d:
            _, wl = workload(d)
            with patch('openai.AsyncOpenAI', return_value=client), \
                    patch.object(bench, '_one_request', side_effect=request) as send, \
                    patch.object(bench, 'PowerMonitor', return_value=power), \
                    patch.object(bench.time, 'perf_counter', side_effect=[1, 3]), \
                    patch.object(quality, 'score_measured_requests', side_effect=score):
                row = asyncio.run(bench.run_concurrency_level('', 'model', 2, wl, 3, warmup_requests=2))
        self.assertEqual(send.call_count, 8)  # Two warmups; no separate QA calls.
        self.assertEqual(events[-2:], ['stop', 'score'])
        self.assertEqual(row['requests'], 6)
        self.assertEqual(row['quality']['requests'], 6)
        self.assertEqual(row['quality']['unique_questions'], 2)
        self.assertEqual(row['quality']['failed'], 1)
        self.assertEqual(row['qa_exact_match'], .5)
        self.assertEqual(row['qa_incomplete_reasoning'], 1)
        self.assertEqual(row['length_limited_requests'], 1)
        self.assertEqual(row['run_energy_j'], 20)
        self.assertIsNone(row['joules_per_output_token'])
        by_id = {r['request_id']: r for r in row['request_results']}
        self.assertEqual(by_id[2]['raw_answer'], 'partial')
        self.assertFalse(by_id[2]['correct'])
        self.assertEqual(by_id[5]['question_id'], 'rome')
        self.assertEqual(by_id[0]['reference_answers'], ['Paris'])

    def test_sweep_does_not_overwrite_trial_quality_with_preflight_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            _, wl = workload(d)
            summary = dict(evaluation_mode='measured_qa', score=.75)
            with patch.object(bench, 'run_concurrency_level', AsyncMock(return_value=dict(
                    output_tok_s=10, failed=0, quality=summary))):
                rows = asyncio.run(bench.sweep('', 'model', [1,2], wl, 'q4',
                    metadata={'quality': None}, repeats=2))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['quality']['score'] == .75 for r in rows))

    def test_quality_aggregation_uses_all_trials_and_filters_mean_score(self):
        with tempfile.TemporaryDirectory() as d:
            _, wl = workload(d)
            rows = []
            for i, answer in enumerate(('Paris', 'wrong')):
                requests = [bench.request_result(True, raw_answer=answer)]
                q = quality.score_measured_requests(requests, wl)
                rows.append(dict(config_id='a', trial_id=str(i), output_tok_s=10,
                    latency_s_p95=1, ttft_s_p95=.1, joules_per_output_token=2,
                    run_energy_j=20, energy_valid=True, token_counts_exact=True,
                    quality=q, qa_score=q['score'], qa_exact_match=q['metrics']['exact_match'],
                    qa_bleu=q['metrics']['bleu']['score']))
            data = analysis.aggregate(rows)
            self.assertEqual(data[0]['quality']['score'], .5)
            self.assertEqual(data[0]['quality']['trials'], 2)
            self.assertEqual(data[0]['qa_exact_match'], .5)
            self.assertEqual(data[0]['quality']['metrics']['exact_match'], .5)
            self.assertEqual(data[0]['quality']['minimum_unique_questions'], 1)
            # A threshold above the two-trial mean must not keep the first trial's perfect score.
            with self.assertRaisesRegex(ValueError, 'No valid energy trials'):
                analysis.export(rows, d, min_quality=.75)
            conflicting = copy.deepcopy(rows)
            conflicting[1]['quality']['max_tokens'] = 1024
            with self.assertRaisesRegex(ValueError, 'one dataset and scoring protocol'):
                analysis.aggregate(conflicting)

    def test_cli_uses_qa_as_the_measured_workload(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = workload(d)
            inputs = Path(d) / 'inputs'
            inputs.mkdir()
            path.rename(inputs / path.name)
            rc, _, _, run, _, _ = test_llama_cpp.LlamaSweepTests().run_cli(d,
                extra=['--qa-dataset', str(inputs / path.name)])
        self.assertEqual(rc, 0)
        wl = run.call_args.args[3]
        self.assertEqual(wl['evaluation_mode'], 'measured_qa')
        self.assertIsNone(wl['max_output_tokens'])
        self.assertEqual(wl['prompts'][0]['answers'], ['Paris'])


class TrialCoverageTest(unittest.TestCase):
    def test_full_dataset_repeats_identical_questions_at_every_concurrency(self):
        tasks = [dict(id=str(i), prompt=f'Question {i}?', answers=['answer']) for i in range(19)]
        wl = dict(bench.make_workload(), prompts=tasks)
        submitted = []
        active = peak = 0

        async def request(client, model, workload, seed):
            nonlocal active, peak
            submitted.append((seed, bench.make_prompt(workload, seed)))
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.002 if seed % 2 else .001)
            active -= 1
            return bench.request_result(True, seed, token_count_source='server', output_tokens=1, latency_s=.001)

        with patch('openai.AsyncOpenAI', return_value=Mock(close=AsyncMock())), \
             patch.object(bench, '_one_request', side_effect=request):
            for concurrency in (1, 4, 16):
                for _ in range(2):
                    submitted.clear()
                    peak = 0
                    row = asyncio.run(bench.run_concurrency_level('', 'm', concurrency, wl,
                        full_dataset=True, request_offset=999, monitor_gpu=False))
                    self.assertEqual(submitted, [(i, t['prompt']) for i, t in enumerate(tasks)])
                    self.assertEqual(row['requests'], 19)
                    self.assertEqual(row['output_tokens'], 19)
                    self.assertEqual(peak, concurrency)
                    self.assertEqual(active, 0)
                    self.assertEqual(row['measurement_mode'], 'full_dataset_v1')

    def test_trial_questions_are_seeded_and_new_each_trial(self):
        trials = [bench.trial_questions(100, 3, 42, t) for t in range(30)]
        self.assertEqual(trials, [bench.trial_questions(100, 3, 42, t) for t in range(30)])
        self.assertEqual(len({q for t in trials for q in t}), 90)
        self.assertNotEqual(trials[0], bench.trial_questions(100, 3, 7, 0))
        self.assertNotEqual(sorted(trials[0]), [0, 1, 2])

    def test_shared_questions_every_agent_asks_all_in_its_own_order(self):
        tasks = [dict(id=str(i), prompt=f'Question {i}?', answers=['answer']) for i in range(100)]
        wl = dict(bench.make_workload(), prompts=tasks)
        questions = bench.trial_questions(100, 3, 42, 0)
        submitted = []
        active = peak = 0

        async def request(client, model, workload, seed):
            nonlocal active, peak
            submitted.append(seed)
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.001)
            active -= 1
            return bench.request_result(True, seed, token_count_source='server', output_tokens=1, latency_s=.001)

        with patch('openai.AsyncOpenAI', return_value=Mock(close=AsyncMock())), \
             patch.object(bench, '_one_request', side_effect=request):
            for concurrency in (1, 4, 16):
                submitted.clear()
                peak = 0
                row = asyncio.run(bench.run_concurrency_level('', 'm', concurrency, wl, 3,
                    monitor_gpu=False, questions=questions, order_seed='42/0'))
                self.assertEqual(row['requests'], 3 * concurrency)
                self.assertEqual(len(set(submitted)), 3 * concurrency)  # unique request ids
                self.assertEqual(sorted(s % 100 for s in submitted), sorted(questions * concurrency))
                self.assertEqual(peak, concurrency)
                self.assertEqual(row['measurement_mode'], 'shared_questions_v1')
                self.assertEqual(row['trial_questions'], [str(q) for q in questions])
        orders = {tuple(i % 100 for i in bench.agent_request_ids(questions, 100, a, '42/0')) for a in range(16)}
        self.assertGreater(len(orders), 1)  # agents do not all ask in the same order
        self.assertTrue(all(sorted(o) == sorted(questions) for o in orders))

    def test_shared_question_sweeps_reuse_trial_questions_at_every_concurrency(self):
        row = dict(output_tok_s=10, failed=0)
        wl = dict(bench.make_workload(), prompts=[dict(id=str(i), prompt='q') for i in range(100)])
        with patch.object(bench, 'run_concurrency_level', AsyncMock(return_value=row)) as run:
            asyncio.run(bench.sweep('', 'm', [1, 4, 16], wl, 'q4', requests_per_agent=3,
                                    repeats=2, seed=42, warmup_trials=1, shared_questions=True))
        calls = run.await_args_list
        warmup, measured = calls[0], calls[1:]
        self.assertEqual(len(measured), 6)
        by_trial = {}
        for call in measured:
            by_trial.setdefault(call.kwargs['order_seed'], set()).add(tuple(call.kwargs['questions']))
        self.assertEqual({k: len(v) for k, v in by_trial.items()}, {'42/0': 1, '42/1': 1})
        self.assertEqual(warmup.kwargs['questions'], bench.trial_questions(100, 3, 42, 2))
        with self.assertRaisesRegex(ValueError, 'shared_questions'):
            asyncio.run(bench.sweep('', 'm', [1], wl, 'q4', shared_questions=True, full_dataset=True))

    def test_full_dataset_sweeps_start_each_trial_at_zero(self):
        row = dict(output_tok_s=10, failed=0)
        with patch.object(bench, 'run_concurrency_level', AsyncMock(return_value=row)) as run:
            asyncio.run(bench.sweep('', 'm', [1, 4, 16], bench.make_workload(), 'q4',
                repeats=3, full_dataset=True))
        self.assertEqual(run.await_count, 9)
        self.assertTrue(all(c.kwargs['full_dataset'] and c.kwargs['request_offset'] == 0 for c in run.await_args_list))

    def test_trials_continue_through_the_dataset(self):
        row = dict(output_tok_s=10, failed=0, energy_valid=True, token_counts_exact=True)
        with patch.object(bench, 'run_concurrency_level', AsyncMock(return_value=row)) as run:
            asyncio.run(bench.sweep('', 'm', [1, 4], bench.make_workload(), 'q4',
                                    requests_per_agent=3, repeats=3))
        offsets = {(call.args[2], call.kwargs['request_offset']) for call in run.await_args_list}
        self.assertEqual(offsets, {(1, 0), (1, 3), (1, 6), (4, 0), (4, 12), (4, 24)})
