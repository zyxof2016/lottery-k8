from collections import Counter
from dataclasses import replace
import gzip
import json
from math import comb
from pathlib import Path
import tempfile
import unittest

from src.optimizer import generate_optimized_portfolio
from src.research.pool11_accuracy import (BASELINES, CANDIDATES, comparison_keys,
    evaluate, forecasts, observation, pool_tickets, uniform_reference)
from test_research import sample_history, small_config


class Pool11AccuracyTests(unittest.TestCase):
    def test_current_and_future_labels_do_not_change_either_candidate_family(self):
        records = sample_history(85)
        config = small_config(warmup=60, refit_interval=20)
        reference = next(forecasts(records, config))
        changed = [*records[:60], *[replace(r, numbers=frozenset(range(61,81))) for r in records[60:]]]
        self.assertEqual(reference, next(forecasts(changed, config)))
        self.assertLess(reference['data_cutoff'], reference['issue'])
        self.assertLess(reference['targeted_weight_training_cutoff'], reference['issue'])
        self.assertLess(reference['candidate_training']['training_cutoff'], reference['issue'])

    def test_every_candidate_keeps_eleven_numbers_budget_and_multiplicities(self):
        for row in forecasts(sample_history(64), small_config(warmup=60)):
            self.assertEqual(set(row['tickets']), set((*BASELINES, *CANDIDATES)))
            for tickets in row['tickets'].values():
                self.assertEqual(len(tickets), 11)
                self.assertEqual(len({n for t in tickets for n in t}), 11)
                self.assertEqual(sorted(Counter(tuple(t) for t in tickets).values()), [1,1,1,8])
                self.assertTrue(all(len(t) == len(set(t)) == 10 for t in tickets))

    def test_selection_control_reproduces_actual_per_issue_allocation(self):
        for issue in ('2025349', '2025350', '2026287'):
            _, original, _ = generate_optimized_portfolio(issue, 886688, 'compound11_return', per_issue=True)
            pool = {n for t in original for n in t}
            self.assertEqual(original, pool_tickets(pool, issue, 886688))
        with self.assertRaises(ValueError):
            pool_tickets([1]*11, '2026287', 1)

    def test_coverage_and_cash_refund_are_separate_and_added_minus_dropped_reconciles(self):
        pool = set(range(1,12)); original = set(range(6,17))
        tickets = pool_tickets(pool, '2026287', 886688)
        empty = observation(tickets, set(range(61,81)), '2026287', original)
        self.assertEqual(empty['pool_hits'], 0)
        self.assertEqual(empty['fixed_break_even'], 1)
        self.assertEqual(empty['positive_hit_break_even'], 0)
        self.assertEqual(empty['fixed_profitable'], 0)
        draw = set(range(1,6)) | set(range(66,81))
        result = observation(tickets, draw, '2026287', original)
        self.assertEqual(result['pool_hits'], 5)
        self.assertEqual(result['draw_recall'], .25)
        self.assertEqual(result['pool_precision'], 5/11)
        self.assertEqual(result['pool_hits']-len(original & draw),
                         result['added_winners']-result['dropped_winners'])

    def test_uniform_reference_matches_independent_hypergeometric_form(self):
        reference = uniform_reference()
        alternative = [comb(20,h)*comb(60,11-h)/comb(80,11) for h in range(12)]
        for a,b in zip(reference['pool_hit_pmf'], alternative):
            self.assertAlmostEqual(a,b,places=15)
        self.assertAlmostEqual(sum(reference['pool_hit_pmf']), 1)
        self.assertAlmostEqual(sum(h*p for h,p in enumerate(alternative)),2.75)
        self.assertEqual(reference['draw_recall'],.1375)

    def test_report_retains_all_comparisons_and_never_promotes_short_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trace.gz'
            report = evaluate(sample_history(85), small_config(warmup=60), path)
            with gzip.open(path, 'rt') as handle:
                rows = [json.loads(line) for line in handle]
        self.assertEqual(report['periods'],25)
        self.assertEqual(report['joint_comparison_count'],2*len(comparison_keys()))
        self.assertEqual(report['joint_comparison_count'],90)
        self.assertEqual(report['final_segment_periods'],5)
        self.assertFalse(report['default_replacement_allowed'])
        self.assertEqual(report['historically_qualified_models'],[])
        for name in (*BASELINES,*CANDIDATES):
            full = report['strategies'][name]['full']
            self.assertEqual(full['total_cost'],550)
            self.assertEqual(sum(full['pool_hit_counts'].values()),25)
        for row in rows:
            self.assertLess(row['data_cutoff'],row['issue'])
            self.assertEqual(row['observations']['original_fixed']['pool_hits'],
                len(set(row['draw_numbers']) & {n for t in row['tickets']['original_fixed'] for n in t}))

    def test_published_report_is_bound_to_evaluated_predictors_and_selector(self):
        import hashlib
        from src.research.audit import read_checked
        root = Path(__file__).resolve().parents[1]
        report = read_checked(root/'src/web/static/research/pool11-coverage-v1.json')['payload']
        self.assertEqual(report['periods'],2007)
        self.assertEqual(report['joint_comparison_count'],90)
        self.assertEqual(report['final_segment_periods'],400)
        self.assertEqual(report['historically_qualified_models'],[])
        for name in ('src/research/pool11_accuracy.py','src/research/engine.py',
                     'src/number_predictor.py','src/research/number_accuracy.py'):
            self.assertEqual(report['source'][name],hashlib.sha256((root/name).read_bytes()).hexdigest())

    def test_api_reports_missing_and_rejects_tampering(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.research.audit import write_new
        from src.web.review_api import router
        app = FastAPI(); app.include_router(router)
        with TestClient(app) as client, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            with patch('src.web.review_api.POOL11_REPORT',path):
                self.assertFalse(client.get('/api/recommendations/pool11-coverage').json()['available'])
                envelope = write_new(path,{'periods':2007})
                self.assertEqual(client.get('/api/recommendations/pool11-coverage').json(),
                                 {'available':True,**envelope})
                envelope['payload']['periods'] = 2008
                path.write_text(json.dumps(envelope))
                self.assertEqual(client.get('/api/recommendations/pool11-coverage').status_code,409)


if __name__ == '__main__':
    unittest.main()
