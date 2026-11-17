from dataclasses import replace
import json
from math import comb
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import approx_fprime

from src.minimum_pool import (MinimumPoolRanker, POLICY, budget_loss, calibrated_size,
                              soft_pool, uniform_size)
from src.research.minimum_pool import calibration_sizes, collect, compare, fixed_pool_hits, required_prefixes
from src.research.config import ResearchConfig
from test_rank_focus import signal
from test_research import sample_history, small_config


def orders(names=('fusion_adaptive', 'uniform')):
    return {name: list(range(80, 0, -1)) for name in names}


class MinimumPoolRankerTests(unittest.TestCase):
    def test_budget_objective_has_correct_implicit_gradient_and_fixed_capacity(self):
        rng = np.random.default_rng(31)
        positive, negative = rng.random((3, 2, 20, 8)), rng.random((3, 2, 60, 8))
        beta = rng.normal(size=16)
        _, gradient = budget_loss(beta, positive, negative)
        numeric = []
        for i in range(len(beta)):
            offset = np.zeros_like(beta); offset[i] = 1e-5
            numeric.append((budget_loss(beta+offset, positive, negative)[0]
                            - budget_loss(beta-offset, positive, negative)[0])/2e-5)
        np.testing.assert_allclose(gradient, numeric, atol=2e-7)
        for budget in (10, 20, 30):
            pool = soft_pool(rng.normal(size=(3, 2, 80)), budget)
            np.testing.assert_allclose(pool.sum(axis=-1), budget, atol=1e-8)
            self.assertTrue((pool > 0).all() and (pool < 1).all())

    def test_small_pool_learning_recovers_hidden_winners_and_keeps_parent_orders_unchanged(self):
        parents = orders()
        saved = json.loads(json.dumps(parents))
        scores = signal()
        model = MinimumPoolRanker(small_config(weight_window=40), parents)
        for i in range(35):
            model.observe(str(2020001+i), parents, scores, range(1, 21))
        candidate = model.predict('2020036', parents, scores, '2020035')
        self.assertFalse(candidate['fallback'])
        for ranking in candidate['rankings'].values():
            self.assertEqual(set(ranking[:20]), set(range(1, 21)))
        self.assertEqual(parents, saved)
        self.assertLess(candidate['training_cutoff'], candidate['issue'])

    def test_window_and_refit_cutoffs_track_only_labels_actually_fitted(self):
        parents = orders()
        model = MinimumPoolRanker(small_config(weight_window=35), parents)
        for i in range(40):
            model.observe(str(2020001+i), parents, signal(), range(1, 21))
        first = model.predict('2020041', parents, signal(), '2020040')
        model.observe('2020041', parents, signal(), range(61, 81))
        reused = model.predict('2020042', parents, signal(), '2020041')
        refit = model.predict('2020042', parents, signal(), '2020041', refit=True)
        self.assertEqual(first['coefficients'], reused['coefficients'])
        self.assertEqual(refit['training_first_issue'], '2020007')
        self.assertEqual(refit['training_cutoff'], '2020041')
        self.assertEqual(refit['training_periods'], 35)

    def test_insufficient_and_failed_fit_return_the_exact_parent_rankings(self):
        parents = orders()
        model = MinimumPoolRanker(small_config(weight_window=40), parents)
        model.observe('2020001', parents, signal(), range(1, 21))
        first = model.predict('2020002', parents, signal(), '2020001')
        self.assertEqual(first['rankings'], parents)
        self.assertEqual(first['fallback_reason'], 'insufficient_history')
        for i in range(2, 31):
            model.observe(str(2020000+i), parents, signal(), range(1, 21))
        failed = SimpleNamespace(success=False, x=np.zeros(16), fun=1., nit=60)
        with patch('src.minimum_pool.minimize', return_value=failed):
            candidate = model.predict('2020031', parents, signal(), '2020030', refit=True)
        self.assertEqual(candidate['fallback_reason'], 'optimizer_not_converged')
        self.assertEqual(candidate['rankings'], parents)

    def test_invalid_rankings_draws_and_future_cutoffs_never_enter_training(self):
        parents = orders()
        model = MinimumPoolRanker(small_config(), parents)
        model.observe('2020002', parents, signal(), range(1, 21))
        for issue in ('bad', '2020001', '2020002'):
            with self.assertRaises(ValueError):
                model.observe(issue, parents, signal(), range(1, 21))
        for malformed in ({'uniform': [1]*80}, {**parents, 'uniform': [1]*80}):
            with self.assertRaises(ValueError):
                model.observe('2020003', malformed, signal(), range(1, 21))
        with self.assertRaises(ValueError):
            model.observe('2020003', parents, signal(), [1]*20)
        with self.assertRaises(ValueError):
            model.predict('2020003', parents, signal(), '2020001')
        with self.assertRaises(ValueError):
            model.predict('2020003', parents, np.full((7, 80), np.nan), '2020002')
        self.assertEqual(len(model.history), 1)


class MinimumPoolCalibrationTests(unittest.TestCase):
    def test_uniform_pool_is_the_smallest_exact_size_for_each_target(self):
        for target in (10, 15, 18, 20):
            for probability in (.5, .8, .9):
                size = uniform_size(target, probability)
                def coverage(k):
                    return sum(comb(k, h)*comb(80-k, 20-h) for h in
                               range(max(target, k-60), min(k, 20)+1))/comb(80, 20)
                self.assertGreaterEqual(coverage(size), probability)
                self.assertLess(coverage(size-1), probability)
        self.assertEqual(uniform_size(20, .8), 80)

    def test_prior_order_statistic_is_minimal_and_insufficient_samples_use_theory(self):
        p = calibrated_size(list(range(20, 50)), 20, .8)
        self.assertEqual(p['size'], 44)
        self.assertEqual(p['order_statistic'], 25)
        self.assertFalse(p['fallback'])
        self.assertFalse(p['coverage_guaranteed'])
        self.assertTrue(calibrated_size([20]*29)['fallback'])
        self.assertEqual(calibrated_size([20]*29)['size'], 80)
        self.assertEqual(calibrated_size([20]*30, probability=.99)['size'], 80)
        self.assertEqual(calibrated_size([80]*60+[20]*120)['size'], 20)
        capped = calibrated_size([60]*120, 10, .8, limit=20)
        self.assertEqual((capped['size'], capped['uncapped_size']), (20, 60))
        self.assertTrue(capped['capped'])
        self.assertEqual(capped['prior_coverage_at_size'], 0.)

    def test_current_and_later_needs_cannot_shrink_the_current_pool(self):
        rng = np.random.default_rng(25)
        values = rng.integers(50, 81, size=(70, 3, 5))
        before = calibration_sizes(values, probability=.8, limit=80)
        changed = values.copy(); changed[50:] = 80
        after = calibration_sizes(changed, probability=.8, limit=80)
        np.testing.assert_array_equal(before[:51], after[:51])
        self.assertFalse(np.array_equal(before[-1], after[-1]))

    def test_invalid_objectives_and_calibration_values_are_rejected(self):
        for target, probability in ((1, .8), (20, 0), (20, 1), (20, float('nan'))):
            with self.assertRaises(ValueError):
                calibrated_size([], target, probability)
        for values in ([19], [81], [True]):
            with self.assertRaises(ValueError):
                calibrated_size(values)


class MinimumPoolResearchTests(unittest.TestCase):
    def test_current_and_future_draws_change_neither_current_ranking_nor_its_training_cutoff(self):
        records = sample_history(95)
        config = small_config(weight_window=40)
        first = collect(records, config)
        changed = [replace(r, numbers=frozenset(range(61, 81))) if i >= 80 else r
                   for i, r in enumerate(records)]
        other = collect(changed, config)
        index = first['issues'].index(records[80].issue)
        np.testing.assert_array_equal(first['candidate'][:index+1], other['candidate'][:index+1])
        self.assertEqual(first['training_audit'][:index+1], other['training_audit'][:index+1])

    def test_vectorized_prefixes_match_independent_number_lookup(self):
        records = sample_history(5)
        rng = np.random.default_rng(29)
        matrix = np.asarray([[rng.permutation(np.arange(1, 81)) for _ in range(3)] for _ in records])
        needs, indices = required_prefixes(matrix, records, [r.issue for r in records])
        self.assertEqual(indices, list(range(5)))
        for i, record in enumerate(records):
            for j in range(3):
                positions = sorted(matrix[i, j].tolist().index(n)+1 for n in record.numbers)
                self.assertEqual(needs[i, j].tolist(), [positions[k-1] for k in (5, 10, 15, 18, 20)])
                hits = fixed_pool_hits(matrix, records, [r.issue for r in records])
                for size in (10, 20, 30, 40):
                    self.assertEqual(hits[size][i, j], len(set(matrix[i, j, :size]) & record.numbers))

    def test_no_change_controls_cannot_pass_or_manufacture_significance(self):
        records = sample_history(45)
        issues = [r.issue for r in records]
        rng = np.random.default_rng(30)
        matrix = np.asarray([[rng.permutation(np.arange(1, 81)) for _ in range(2)] for _ in records])
        report = compare(matrix, matrix.copy(), records, issues, ['fusion_adaptive', 'uniform'], small_config())
        self.assertEqual(report['joint_family_size'], 12)
        self.assertFalse(report['default_replacement_allowed'])
        for row in report['algorithms'].values():
            self.assertFalse(row['gate']['historical_pass'])
            self.assertTrue(row['gate']['future_confirmation_required'])
        for window in report['inference'].values():
            self.assertIsNone(window['comparisons']['fusion_adaptive/parent']['p_holm_joint'])


class MinimumPoolWebTests(unittest.TestCase):
    def test_api_keeps_pending_unknown_and_every_pool_is_a_true_prefix(self):
        from test_pool_cover import client_fixture
        with client_fixture() as (client, root, records), patch('src.web.review_api.DATA_ROOT', root):
            pending = client.get('/api/recommendations/rank-coverage').json()['issues'][0]['issue']
            response = client.get('/api/recommendations/rank-coverage/'+pending+'?minimum_target=15&minimum_coverage=0.5')
            self.assertEqual(response.status_code, 200, response.text)
            view = response.json()
            self.assertEqual(view['status'], 'pending')
            self.assertEqual(view['minimum_pool_settings'], {'target': 15, 'reference_coverage': .5, 'pool_limit': 20})
            for row in view['algorithms']:
                minimum = row['minimum_pool']
                self.assertFalse(minimum['is_frozen'])
                self.assertFalse(minimum['gate']['default_replacement_allowed'])
                for variant, ranking in (('original', row['ranking']), ('candidate', minimum['candidate_ranking'])):
                    pool = minimum[variant]
                    self.assertEqual(pool['numbers'], ranking[:pool['size']])
                    self.assertIsNone(pool['hits'])
                    self.assertIsNone(pool['covers_target'])
                    self.assertGreaterEqual(pool['size'], 15)
                    self.assertLessEqual(pool['size'], 20)
                self.assertIsNone(minimum['candidate_need'])
            for query in ('minimum_target=19', 'minimum_coverage=1', 'minimum_coverage=nan', 'pool_limit=81'):
                self.assertEqual(client.get('/api/recommendations/rank-coverage/'+pending+'?'+query).status_code, 422)

    def test_changing_target_outcome_cannot_change_its_reconstructed_pool(self):
        from src.fetcher import save_to_csv
        from src.rank_coverage import issue_view
        records = sample_history(95)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_to_csv(records, root/'kl8_history.csv')
            (root/'recommendations.json').write_text(json.dumps({'research': small_config(weight_window=40).to_dict()}))
            before = issue_view(root, records[80].issue, minimum_target=18, minimum_coverage=.5)
            changed = [replace(r, numbers=frozenset(range(61, 81))) if i >= 80 else r
                       for i, r in enumerate(records)]
            save_to_csv(changed, root/'kl8_history.csv')
            after = issue_view(root, records[80].issue, minimum_target=18, minimum_coverage=.5)
            for old, new in zip(before['algorithms'], after['algorithms']):
                self.assertEqual(old['ranking'], new['ranking'])
                self.assertEqual(old['minimum_pool']['candidate_ranking'], new['minimum_pool']['candidate_ranking'])
                for variant in ('original', 'candidate'):
                    self.assertEqual(old['minimum_pool'][variant]['size'], new['minimum_pool'][variant]['size'])
                    self.assertEqual(old['minimum_pool'][variant]['numbers'], new['minimum_pool'][variant]['numbers'])
                    self.assertLess(new['minimum_pool'][variant]['calibration_cutoff'], after['issue'])


if __name__ == '__main__':
    unittest.main()
