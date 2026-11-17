from dataclasses import replace
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.optimize import approx_fprime

from src.pairwise_rank import PairwiseRanker, pairwise_loss
from src.rank_coverage import rankings
from src.research.pairwise_rank import evaluate
from test_rank_focus import signal
from test_research import small_config, sample_history


class PairwiseRankTests(unittest.TestCase):
    def test_gradient_matches_independent_finite_differences(self):
        rng = np.random.default_rng(11); x = rng.normal(size=(23, 7)); beta = rng.normal(size=7)
        _, gradient = pairwise_loss(beta, x)
        numeric = approx_fprime(beta, lambda b: pairwise_loss(b, x)[0], 1e-7)
        np.testing.assert_allclose(gradient, numeric, atol=2e-7)

    def test_pairs_learn_positive_and_negative_collinear_signals(self):
        model = PairwiseRanker(small_config(weight_window=40)); scores = signal(); original = scores.copy()
        for i in range(30): model.observe(str(2020001+i), scores, range(1, 21))
        forecast = model.predict('2020031', scores, '2020030')
        self.assertEqual(set(forecast['ranking'][:20]), set(range(1, 21)))
        self.assertGreater(forecast['coefficients']['hot_number'], 0)
        self.assertLess(forecast['coefficients']['cold_number'], 0)
        self.assertFalse(forecast['fallback'])
        self.assertEqual(model.history[0][1].shape, (20, 7))
        self.assertEqual(model.history[0][2].shape, (60, 7))
        np.testing.assert_array_equal(scores, original)

    def test_compact_history_reconstructs_the_exact_original_pairs_in_order(self):
        rng = np.random.default_rng(12); config = small_config(weight_window=35)
        model = PairwiseRanker(config); expected = []
        for i in range(40):
            scores = rng.random((7, 80)); winners = rng.choice(np.arange(1, 81), 20, replace=False).tolist()
            x = scores.T.copy(); mask = np.asarray([n in winners for n in range(1, 81)])
            expected.append((x[mask, None, :]-x[None, ~mask, :]).reshape(1200, 7))
            model.observe(str(2020001+i), scores, winners)
        dense = np.concatenate(expected[-35:])
        np.testing.assert_array_equal(model._training_pairs(), dense)
        stored = sum(positive.nbytes+negative.nbytes for _, positive, negative in model.history)
        self.assertEqual(stored*15, dense.nbytes)
        beta = rng.random(7)
        old_loss, old_gradient = pairwise_loss(beta, dense)
        loss, gradient = pairwise_loss(beta, model._training_pairs())
        self.assertEqual(old_loss, loss); np.testing.assert_array_equal(old_gradient, gradient)

    def test_training_window_refit_and_unknown_future_are_separate(self):
        model = PairwiseRanker(small_config(weight_window=35))
        for i in range(40): model.observe(str(2020001+i), signal(), range(1, 21))
        a = model.predict('2020041', signal(), '2020040')
        model.observe('2020041', signal(), range(61, 81))
        b = model.predict('2020042', signal(), '2020041')
        c = model.predict('2020042', signal(), '2020041', refit=True)
        self.assertEqual(a['coefficients'], b['coefficients'])
        self.assertEqual(c['training_first_issue'], '2020007')
        self.assertEqual(c['training_cutoff'], '2020041'); self.assertEqual(c['training_periods'], 35)

    def test_insufficient_or_failed_fit_is_explicit_deterministic_fallback(self):
        model = PairwiseRanker(small_config(weight_window=40)); model.observe('2020001', signal(), range(1, 21))
        a = model.predict('2020002', signal(), '2020001')
        self.assertTrue(a['fallback']); self.assertEqual(a['fallback_reason'], 'insufficient_history')
        self.assertEqual(a, model.predict('2020002', signal(), '2020001'))
        for i in range(2, 31): model.observe(str(2020000+i), signal(), range(1, 21))
        with patch('src.pairwise_rank.minimize', return_value=SimpleNamespace(success=False, nit=60, x=np.zeros(7), fun=1.)):
            failed = model.predict('2020031', signal(), '2020030', refit=True)
        self.assertEqual(failed['fallback_reason'], 'optimizer_not_converged')
        self.assertEqual(failed['scores'], [0.]*80)

    def test_invalid_data_and_future_cutoffs_do_not_enter_training(self):
        model = PairwiseRanker(small_config()); model.observe('2020002', signal(), range(1, 21))
        for issue in ('bad', '2020001', '2020002'):
            with self.assertRaises(ValueError): model.observe(issue, signal(), range(1, 21))
        with self.assertRaises(ValueError): model.observe('2020003', signal(), [1]*20)
        with self.assertRaises(ValueError): model.predict('2020003', signal(), '2020001')
        with self.assertRaises(ValueError): model.predict('2020003', np.full((7, 80), np.nan), '2020002')
        self.assertEqual(len(model.history), 1)

    def test_current_and_later_outcomes_cannot_change_current_ranking(self):
        records = sample_history(100); config = small_config(weight_window=40)
        original = {issue: row for issue, _, row in rankings(records, config)}
        changed = records[:80]+[replace(r, numbers=frozenset(range(61, 81))) for r in records[80:]]
        other = {issue: row for issue, _, row in rankings(changed, config)}
        for record in records[:81]:
            if record.issue in original: self.assertEqual(original[record.issue], other[record.issue])

    def test_complete_replay_keeps_all_controls_and_never_promotes_a_short_history(self):
        result = evaluate(sample_history(85), small_config(weight_window=40))
        self.assertEqual(result['periods'], 55)
        self.assertEqual(result['joint_family_size'], 36)
        self.assertEqual(set(result['strategies']), {'pairwise_rank', 'fusion_adaptive', 'ridge_rank', 'uniform'})
        self.assertFalse(result['gate']['historical_pass'])
        self.assertFalse(result['gate']['default_replacement_allowed'])
        self.assertTrue(result['gate']['future_confirmation_required'])
        self.assertGreater(result['next_candidate']['issue'], result['last_issue'])

    def test_report_endpoint_checks_integrity_and_missing_report_stays_absent(self):
        import tempfile
        from pathlib import Path
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.web.review_api import router
        from src.research.audit import write_new
        app = FastAPI(); app.include_router(router)
        with tempfile.TemporaryDirectory() as directory, TestClient(app) as client:
            path = Path(directory)/'report.json'
            with patch('src.web.review_api.PAIRWISE_REPORT', path):
                self.assertFalse(client.get('/api/recommendations/pairwise-rank').json()['available'])
                write_new(path, {'mode': 'retrospective_exploratory', 'periods': 2})
                self.assertEqual(client.get('/api/recommendations/pairwise-rank').json()['payload']['periods'], 2)
                path.write_text('{"payload":{},"sha256":"changed"}')
                self.assertEqual(client.get('/api/recommendations/pairwise-rank').status_code, 409)


if __name__ == '__main__': unittest.main()
