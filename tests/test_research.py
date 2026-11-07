import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from src.fetcher import DrawRecord
from src.research.config import ResearchConfig
from src.research.engine import evaluate, forecast_next, label_forecast, rolling_forecasts
from src.research.pipeline import number_evidence
from src.research.scoring import EXPERTS, fit_weights
from src.research.statistics import adjust_pvalues, block_bootstrap_means, inference


def sample_history(count=80):
    rng = np.random.default_rng(19)
    return [DrawRecord(str(2020001 + i), date(2020, 1, 1) + timedelta(days=i),
                       frozenset(map(int, rng.choice(np.arange(1, 81), 20, replace=False))))
            for i in range(count)]


def small_config(**changes):
    values = dict(warmup=30, feature_window=10, weight_window=15, refit_interval=2,
                  top_k=20, pick_n=4, tickets=4, random_repeats=8,
                  bootstrap_repeats=199, block_length=3)
    values.update(changes)
    return ResearchConfig(**values)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.records = sample_history()
        self.config = small_config()

    def test_current_draw_and_future_do_not_affect_current_forecast(self):
        first = next(rolling_forecasts(self.records, self.config))
        changed = list(self.records)
        changed[30] = replace(changed[30], numbers=frozenset(range(1, 21)))
        changed[31:] = [replace(r, numbers=frozenset(range(61, 81))) for r in changed[31:]]
        self.assertEqual(first, next(rolling_forecasts(changed, self.config)))

    def test_forecast_replays_exact_same_weights_and_pipeline(self):
        expected = list(rolling_forecasts(self.records[:41], self.config))[-1]
        actual = forecast_next(self.records[:40], self.records[40].issue, self.config)
        self.assertEqual(expected, actual)
        self.assertLess(actual['weight_training_cutoff'], actual['issue'])
        self.assertEqual(actual['data_cutoff'], self.records[39].issue)

    def test_all_ablations_have_controlled_candidate_size_and_budget(self):
        forecast = next(rolling_forecasts(self.records, self.config))
        for name, plan in forecast['variants'].items():
            with self.subTest(name=name):
                self.assertEqual(len(set(plan['candidate_pool'])), 20)
                self.assertEqual(len(plan['tickets']), 4)
                self.assertEqual(plan['cost'], 8)
                self.assertEqual(len({tuple(t) for t in plan['tickets']}), 4)
                self.assertTrue(all(len(set(t)) == 4 for t in plan['tickets']))
                self.assertTrue(all(set(t) <= set(plan['candidate_pool']) for t in plan['tickets']))
        variants = forecast['variants']
        self.assertEqual(variants['rescue_all']['core'], variants['rescue_random']['core'])
        for i, name in enumerate(EXPERTS):
            self.assertEqual(variants[f'without:{name}']['weights'][i], 0)
            plan = variants[f'rescue:{name}']
            self.assertTrue(set(plan['rescue']) <= set(forecast['expert_top_k'][name]))

    def test_zero_rescue_quota_and_full_universe_are_valid(self):
        config = replace(self.config, top_k=80, rescue_slots=0)
        forecast = next(rolling_forecasts(self.records, config))
        self.assertTrue(all(len(p['candidate_pool']) == 80 and not p['rescue']
                            for p in forecast['variants'].values()))
        labeled = label_forecast(forecast, self.records[30], config)
        self.assertTrue(all(p['pool_hit_lift'] == 0 for p in labeled['variants'].values()))

    def test_complete_number_funnel_labels_only_after_draw(self):
        forecast = next(rolling_forecasts(self.records, self.config))
        before = number_evidence(forecast, 'rescue_all')
        after = number_evidence(forecast, 'rescue_all', self.records[30].numbers)
        self.assertEqual([r['number'] for r in before], list(range(1, 81)))
        self.assertTrue(all(r['draw_hit'] is None for r in before))
        self.assertEqual(sum(r['draw_hit'] for r in after), 20)
        self.assertEqual(sum(r['ticket_exposure'] for r in after), 16)
        self.assertEqual(sum(r['in_candidate_pool'] for r in after), 20)

    def test_report_increment_is_paired_and_artifacts_are_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            report = evaluate(self.records, self.config, limit=12, output_dir=output)
            traces = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
            self.assertEqual(len(traces), 12)
            self.assertEqual(len(traces[0]['forecast']['expert_scores']['hot_number']), 80)
            self.assertEqual(json.loads((output / 'report.json').read_text())['periods'], 12)
            self.assertEqual(len(report['statistics']['family']), report['statistics']['family_size'])
            expected = np.mean([t['outcome']['variants']['fusion_adaptive']['pool_hits']
                                - t['outcome']['variants']['without:hot_number']['pool_hits'] for t in traces])
            self.assertAlmostEqual(report['statistics']['comparisons']['increment:hot_number/pool_hits']['effect'], expected)
            with self.assertRaises(FileExistsError):
                evaluate(self.records, self.config, output_dir=output)

    def test_paired_bootstrap_and_multiple_testing(self):
        column = np.arange(30, dtype=float)
        boot = block_bootstrap_means(np.column_stack([column, column]), 199, 3, 42)
        np.testing.assert_array_equal(boot[:, 0], boot[:, 1])
        np.testing.assert_allclose(adjust_pvalues([.01, .04, .03]), [.03, .06, .06])
        result = inference(np.zeros((12, 2)), ['a', 'b'], self.config)
        self.assertIsNone(result['comparisons']['a']['p_holm'])
        self.assertIsNone(result['comparisons']['a']['ci95'])
        short = inference(np.zeros((2, 1)), ['a'], self.config)
        self.assertIsNone(short['comparisons']['a']['p_raw'])

    def test_removed_expert_cannot_influence_retrained_weights(self):
        values = np.random.default_rng(12).normal(size=(40, 7))
        active = list(range(1, 7))
        before = fit_weights(values.tolist(), .75, active)
        values[:, 0] += 1000
        after = fit_weights(values.tolist(), .75, active)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(after[0], 0)
        self.assertAlmostEqual(after.sum(), 1)

    def test_invalid_history_and_configuration_fail_before_research(self):
        for records in (self.records[::-1], self.records + [self.records[-1]],
                        [replace(self.records[0], numbers=frozenset({1}))]):
            with self.assertRaises(ValueError):
                next(rolling_forecasts(records, self.config))
        with self.assertRaises(ValueError):
            ResearchConfig(top_k=10, rescue_slots=10)
        with self.assertRaises(ValueError):
            ResearchConfig(warmup=10)
        with self.assertRaises(ValueError):
            forecast_next(self.records, self.records[-1].issue, self.config)


if __name__ == '__main__':
    unittest.main()
