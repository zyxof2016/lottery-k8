from dataclasses import replace
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.optimize import approx_fprime

from src.cover_rank import CoverRanker, cover_loss, worst_winner_weights
from src.rank_coverage import rankings
from src.research.cover_rank import evaluate
from test_rank_focus import signal
from test_research import sample_history, small_config


def separated_batch():
    scores = signal().T
    winners = np.asarray([n <= 20 for n in range(1, 81)])
    return scores[winners][None], scores[~winners][None]


class CoverRankTests(unittest.TestCase):
    def test_gradient_matches_independent_finite_differences(self):
        rng = np.random.default_rng(11)
        positive, negative = rng.random((2, 20, 7)), rng.random((2, 60, 7))
        beta = rng.normal(size=7)
        _, gradient = cover_loss(beta, positive, negative)
        numeric = approx_fprime(beta, lambda value: cover_loss(value, positive, negative)[0], 1e-7)
        np.testing.assert_allclose(gradient, numeric, atol=2e-6)

    def test_zero_signal_treats_winners_equally_and_separation_lowers_the_loss(self):
        positive, negative = separated_batch()
        weights = worst_winner_weights(np.zeros(7), positive, negative)
        np.testing.assert_allclose(weights, np.full((1, 20), .05))
        good = np.zeros(7); good[0] = 1.; good[1] = -1.
        self.assertLess(cover_loss(good, positive, negative)[0], cover_loss(np.zeros(7), positive, negative)[0])
        self.assertLess(cover_loss(good, positive, negative)[0], cover_loss(-good, positive, negative)[0])

    def test_the_winner_left_behind_receives_the_largest_weight(self):
        positive = np.ones((1, 20, 7)); positive[0, 0] = 0.
        negative = np.full((1, 60, 7), .5)
        beta = np.zeros(7); beta[0] = 8.
        weights = worst_winner_weights(beta, positive, negative)[0]
        self.assertEqual(int(np.argmax(weights)), 0)
        self.assertGreater(weights[0], .5)
        self.assertGreater(weights[0], weights[1:].max())
        self.assertAlmostEqual(float(weights.sum()), 1.)

    def test_pairs_learn_positive_and_negative_collinear_signals(self):
        model = CoverRanker(small_config(weight_window=40))
        scores = signal(); original = scores.copy()
        for i in range(30):
            model.observe(str(2020001 + i), scores, range(1, 21))
        forecast = model.predict('2020031', scores, '2020030')
        self.assertEqual(set(forecast['ranking'][:20]), set(range(1, 21)))
        self.assertGreater(forecast['coefficients']['hot_number'], 0)
        self.assertLess(forecast['coefficients']['cold_number'], 0)
        self.assertFalse(forecast['fallback'])
        self.assertEqual(forecast['score_kind'], 'cover_rank_signal_not_probability')
        np.testing.assert_array_equal(scores, original)

    def test_training_window_refit_and_unknown_future_are_separate(self):
        model = CoverRanker(small_config(weight_window=35))
        for i in range(40):
            model.observe(str(2020001 + i), signal(), range(1, 21))
        first = model.predict('2020041', signal(), '2020040')
        model.observe('2020041', signal(), range(61, 81))
        held = model.predict('2020042', signal(), '2020041')
        refit = model.predict('2020042', signal(), '2020041', refit=True)
        self.assertEqual(first['coefficients'], held['coefficients'])
        self.assertEqual(refit['training_first_issue'], '2020007')
        self.assertEqual(refit['training_cutoff'], '2020041')
        self.assertEqual(refit['training_periods'], 35)

    def test_insufficient_or_failed_fit_is_explicit_deterministic_fallback(self):
        model = CoverRanker(small_config(weight_window=40))
        model.observe('2020001', signal(), range(1, 21))
        first = model.predict('2020002', signal(), '2020001')
        self.assertTrue(first['fallback'])
        self.assertEqual(first['fallback_reason'], 'insufficient_history')
        self.assertEqual(first, model.predict('2020002', signal(), '2020001'))
        for i in range(2, 31):
            model.observe(str(2020000 + i), signal(), range(1, 21))
        with patch('src.cover_rank.minimize', return_value=SimpleNamespace(success=False, nit=60, x=np.zeros(7), fun=1.)):
            failed = model.predict('2020031', signal(), '2020030', refit=True)
        self.assertEqual(failed['fallback_reason'], 'optimizer_not_converged')
        self.assertEqual(failed['scores'], [0.] * 80)

    def test_invalid_data_and_future_cutoffs_do_not_enter_training(self):
        model = CoverRanker(small_config())
        model.observe('2020002', signal(), range(1, 21))
        for issue in ('bad', '2020001', '2020002'):
            with self.assertRaises(ValueError):
                model.observe(issue, signal(), range(1, 21))
        with self.assertRaises(ValueError):
            model.observe('2020003', signal(), [1] * 20)
        with self.assertRaises(ValueError):
            model.predict('2020003', signal(), '2020001')
        with self.assertRaises(ValueError):
            model.predict('2020003', np.full((7, 80), np.nan), '2020002')
        self.assertEqual(len(model.history), 1)
        with self.assertRaises(ValueError):
            cover_loss(np.zeros(7), np.zeros((1, 19, 7)), np.zeros((1, 60, 7)))

    def test_current_and_later_outcomes_cannot_change_current_ranking(self):
        records = sample_history(90)
        config = small_config(weight_window=40)
        original = {issue: row['cover_rank'] for issue, _, row in rankings(records, config)}
        changed = records[:70] + [replace(record, numbers=frozenset(range(61, 81))) for record in records[70:]]
        other = {issue: row['cover_rank'] for issue, _, row in rankings(changed, config)}
        for record in records[:71]:
            if record.issue in original:
                self.assertEqual(original[record.issue], other[record.issue])

    def test_complete_replay_keeps_the_gate_closed_on_a_short_history(self):
        result = evaluate(sample_history(85), small_config(weight_window=40, bootstrap_repeats=199))
        self.assertEqual(result['periods'], 55)
        self.assertEqual(result['joint_family_size'], 48)
        self.assertEqual(set(result['strategies']),
                         {'cover_rank', 'fusion_adaptive', 'pairwise_rank', 'ridge_rank', 'uniform'})
        self.assertFalse(result['gate']['historical_pass'])
        self.assertFalse(result['gate']['default_replacement_allowed'])
        self.assertTrue(result['gate']['future_confirmation_required'])
        self.assertGreater(result['next_candidate']['issue'], result['last_issue'])
        self.assertIn('minimum_prefix_for_all', result['strategies']['cover_rank']['full'])

    def test_report_endpoint_checks_integrity_and_missing_report_stays_absent(self):
        import tempfile
        from pathlib import Path
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.web.review_api import router
        from src.research.audit import write_new
        app = FastAPI(); app.include_router(router)
        with tempfile.TemporaryDirectory() as directory, TestClient(app) as client:
            path = Path(directory) / 'report.json'
            with patch('src.web.review_api.COVER_REPORT', path):
                self.assertFalse(client.get('/api/recommendations/cover-rank').json()['available'])
                write_new(path, {'mode': 'retrospective_exploratory', 'periods': 2})
                self.assertEqual(client.get('/api/recommendations/cover-rank').json()['payload']['periods'], 2)
                path.write_text('{"payload":{},"sha256":"changed"}')
                self.assertEqual(client.get('/api/recommendations/cover-rank').status_code, 409)


if __name__ == '__main__':
    unittest.main()
