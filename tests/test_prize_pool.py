from dataclasses import replace
from itertools import combinations
from math import comb, log
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.play_plans import NumberMode, generate_compound, generate_single_multi
from src.prize_pool import (GAMES, METHOD, PrizePoolRanker, apply_prize_pool,
    forecast_prize_pool, prize_loss, prize_threshold, rolling_prize_forecasts)
from test_research import sample_history, small_config


class PrizeLossTests(unittest.TestCase):
    def test_loss_and_gradient_match_independent_subset_enumeration(self):
        rng = np.random.default_rng(813)
        x = rng.normal(size=(7, 3))*.3
        beta = np.array([.2, -.1, .4])
        weights = np.exp(x@beta)
        subsets = list(combinations(range(7), 3))
        masses = np.array([np.prod(weights[list(s)]) for s in subsets])
        moments = np.array([x[list(s)].sum(axis=0) for s in subsets])
        won = np.array([sum(i < 3 for i in s) >= 2 for s in subsets])
        loss = log(masses.sum())-log(masses[won].sum())+.5*np.dot(beta, beta)/2
        gradient = (masses@moments/masses.sum()
                    - masses[won]@moments[won]/masses[won].sum()+.5*beta)
        actual, derivative = prize_loss(beta, x[None, :3], x[None, 3:], 3, 2)
        self.assertAlmostEqual(actual, loss, places=12)
        np.testing.assert_allclose(derivative, gradient, atol=1e-12)

    def test_analytic_gradient_matches_central_differences_for_all_games(self):
        rng = np.random.default_rng(66)
        positive = rng.uniform(-.5, .5, (3, 20, 7))
        negative = rng.uniform(-.5, .5, (3, 60, 7))
        beta = rng.normal(size=7)*.1
        for n, m in GAMES:
            target = prize_threshold(n, m)
            _, analytic = prize_loss(beta, positive, negative, m, target)
            numeric = []
            for j in range(7):
                offset = np.eye(7)[j]*1e-5
                numeric.append((prize_loss(beta+offset, positive, negative, m, target)[0]
                               - prize_loss(beta-offset, positive, negative, m, target)[0])/2e-5)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9)

    def test_zero_coefficients_recover_fixed_cardinality_hypergeometric(self):
        for n, m in GAMES:
            target = prize_threshold(n, m)
            loss, _ = prize_loss(np.zeros(2), np.ones((1, 20, 2)), np.zeros((1, 60, 2)), m, target)
            mass = sum(comb(20, h)*comb(60, m-h) for h in range(target, m+1))/comb(80, m)
            self.assertAlmostEqual(loss, -log(mass), places=12)
        self.assertEqual([prize_threshold(n, m) for n, m in GAMES], [4, 5, 5])

    def test_constant_feature_cannot_change_a_fixed_size_subset(self):
        rng = np.random.default_rng(11)
        p, q = rng.normal(size=(2, 20, 2))*.1, rng.normal(size=(2, 60, 2))*.1
        p[:, :, 0] = q[:, :, 0] = .7
        loss, gradient = prize_loss(np.array([.3, -.2]), p, q, 10, 4, penalty=0)
        other, _ = prize_loss(np.array([-1., -.2]), p, q, 10, 4, penalty=0)
        self.assertAlmostEqual(loss, other, places=12)
        self.assertAlmostEqual(gradient[0], 0., places=12)


class PrizePoolTests(unittest.TestCase):
    def test_runtime_prefix_matches_independent_chronological_learner(self):
        rows, config = sample_history(88), small_config(weight_window=40)
        for forecast in rolling_prize_forecasts(rows, config):
            if forecast['issue'] not in (rows[30].issue, rows[51].issue, rows[87].issue):
                continue
            for n, m in GAMES:
                expected = forecast['games'][f'{n}:{m}']
                actual = forecast_prize_pool(rows, forecast['issue'], n, m, config=config)
                for key in ('ranking', 'coefficients', 'training_cutoff', 'fallback', 'refit_issue'):
                    self.assertEqual(actual[key], expected[key], (forecast['issue'], n, m, key))

    def test_current_and_future_labels_cannot_change_recommendation(self):
        rows = sample_history(140)
        issue = rows[121].issue
        before = forecast_prize_pool(rows, issue, 9, 10)
        altered = [replace(r, numbers=frozenset(range(61, 81))) if r.issue >= issue else r for r in rows]
        self.assertEqual(before, forecast_prize_pool(altered, issue, 9, 10))
        self.assertLess(before['training_cutoff'], issue)
        self.assertLess(before['data_cutoff'], issue)
        self.assertEqual(before['history_count'], 121)
        before['ranking'][0] = -1
        self.assertNotIn(-1, forecast_prize_pool(rows, issue, 9, 10)['ranking'])

    def test_membership_changes_preserve_complete_compounds_and_single_cost(self):
        rows = sample_history(130)
        for n, m in GAMES:
            if (n, m) == (10, 10):
                plan = generate_single_multi(n, '2020131', 1, 886688, NumberMode.PER_ISSUE)
            else:
                plan = generate_compound(n, '2020131', m, 886688, NumberMode.PER_ISSUE)
            original = plan.expanded_tickets()
            meta = apply_prize_pool(plan, rows)
            self.assertFalse(meta['fallback'])
            self.assertEqual((len(plan.expanded_tickets()), plan.cost), (comb(m, n), comb(m, n)*2))
            self.assertEqual(len({tuple(t) for t in plan.expanded_tickets()}), comb(m, n))
            self.assertEqual(meta['baseline_tickets'], original)
            self.assertEqual(meta['selected_numbers'], sorted(meta['ranking'][:m]))
            self.assertTrue(plan.strategy_name.endswith(':'+METHOD))
        fixed = generate_compound(9, '2020131', 10, 886688)
        with self.assertRaises(ValueError):
            apply_prize_pool(fixed, rows)

    def test_short_history_and_optimizer_failure_retain_exact_legacy_pool(self):
        rows = sample_history(50)
        plan = generate_compound(9, '2020051', 10, 886688, NumberMode.PER_ISSUE)
        numbers = plan.compound_numbers.copy()
        self.assertTrue(apply_prize_pool(plan, rows)['fallback'])
        self.assertEqual(plan.compound_numbers, numbers)
        model = PrizePoolRanker(small_config(weight_window=40), 9, 10)
        scores = np.tile(np.linspace(0, 1, 80), (7, 1))
        for r in rows:
            model.observe(r.issue, scores, r.numbers)
        failure = SimpleNamespace(success=False, fun=float('nan'), x=np.full(7, np.nan), nit=60)
        with patch('src.prize_pool.minimize', return_value=failure):
            forecast = model.predict('2020051', scores, rows[-1].issue)
        self.assertTrue(forecast['fallback'])
        self.assertEqual(forecast['fallback_reason'], 'optimizer_not_converged')
        self.assertEqual(set(forecast['coefficients'].values()), {0.})

    def test_unsupported_geometry_and_forward_training_are_rejected(self):
        for n, m in ((9, 11), (8, 10), (10, 12)):
            with self.assertRaises(ValueError):
                prize_threshold(n, m)
        model = PrizePoolRanker(small_config(), 9, 10)
        scores = np.zeros((7, 80))
        model.observe('2020100', scores, range(1, 21))
        with self.assertRaises(ValueError):
            model.predict('2020100', scores, '2020099')


class PrizePoolWebTests(unittest.TestCase):
    def setUp(self):
        from test_web import WebTests
        WebTests.setUp(self)
        from src.fetcher import save_to_csv
        save_to_csv(sample_history(140), self.draws)

    def test_generation_save_and_archive_preserve_training_evidence(self):
        from src.research.audit import read_checked
        for n, m in GAMES:
            body = {'pick_n': n, 'mode': 'single_multi' if m == n else 'compound', 'bets': 1,
                    'pool_size': m, 'issue': '2020141', 'number_mode': 'per_issue', 'selection_method': METHOD}
            response = self.client.post('/api/plans/generate', json=body)
            self.assertEqual(response.status_code, 200, response.text)
            plan = response.json()['plan']
            self.assertFalse(plan['pool_metadata']['fallback'])
            self.assertEqual(plan['bet_count'], comb(m, n))
            self.assertEqual(len(plan['pool_evidence']), 80)
            def browser_json(value):
                if isinstance(value, dict):
                    return {k: browser_json(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [browser_json(v) for v in value]
                if type(value) is float and value.is_integer():
                    return int(value)
                return value
            plan = browser_json(plan)
            saved = self.client.post('/api/records', json=plan)
            self.assertEqual(saved.status_code, 200, saved.text)
            from src.play_store import load_play
            record = next(r.to_dict() for r in load_play(self.store) if r.id == saved.json()['id'])
            self.assertEqual(record['pool_metadata'], plan['pool_metadata'])
            archive_id = plan['recommendation_archive']['archive_id']
            archived = read_checked(self.draws.parent/'recommendations/interactive/2020141'/f'{archive_id}.json')['payload']
            self.assertEqual(archived['data_cutoff'], '2020140')
            self.assertEqual(archived['plan']['pool_metadata'], plan['pool_metadata'])
            plan['pool_metadata']['fallback'] = 0
            self.assertEqual(self.client.post('/api/records', json=plan).status_code, 400)
            plan['pool_metadata']['fallback'] = False
            plan['pool_metadata']['training_cutoff'] = '2020141'
            self.assertEqual(self.client.post('/api/records', json=plan).status_code, 400)

    def test_model_backtest_matches_period_by_period_runtime_not_legacy(self):
        from src.compound_profile import outcome
        from src.fetcher import load_from_csv
        rows = load_from_csv(self.draws)
        for n, m in ((9, 10), (10, 10)):
            observations = []
            baseline = []
            for r in rows[100:]:
                candidate = forecast_prize_pool(rows, r.issue, n, m)
                self.assertFalse(candidate['fallback'])
                observations.append(outcome(n, m, len(set(candidate['ranking'][:m]) & r.numbers), r.issue))
                old = (generate_single_multi(n, r.issue, 1, 886688, NumberMode.PER_ISSUE)
                       if n == m else generate_compound(n, r.issue, m, 886688, NumberMode.PER_ISSUE))
                numbers = {v for t in old.expanded_tickets() for v in t}
                baseline.append(outcome(n, m, len(numbers & r.numbers), r.issue))
            response = self.client.post('/api/backtest/custom', json={'pick_n': n,
                'mode': 'single_multi' if n == m else 'compound', 'pool_size': m, 'bets': 1,
                'selection_method': METHOD, 'number_mode': 'per_issue'})
            self.assertEqual(response.status_code, 200, response.text)
            report = response.json()['report']
            self.assertEqual(report['first_issue'], rows[100].issue)
            self.assertEqual(report['total_draws'], 40)
            self.assertEqual(report['any_prize_periods'], sum(r['any_prize'] for r in observations))
            self.assertEqual(report['total_fixed_prize'], sum(r['fixed_prize'] for r in observations))
            self.assertEqual(report['recommendation_review']['full']['positive_hit_prize_periods'],
                             sum(r['positive_hit_prize'] for r in observations))
            self.assertEqual(report['recommendation_review']['baseline']['full']['positive_hit_prize_periods'],
                             sum(r['positive_hit_prize'] for r in baseline))


class PrizePoolResearchTests(unittest.TestCase):
    def test_all_games_metrics_references_and_windows_share_one_correction(self):
        from src.research.prize_pool_accuracy import evaluate, PROTOCOL
        report = evaluate(sample_history(75), small_config())
        self.assertEqual(report['joint_comparisons'], PROTOCOL['joint_family_size'])
        self.assertEqual(set(report['games']), {'9:10', '10:10', '10:11'})
        for game in report['games'].values():
            self.assertFalse(game['gate']['default_replacement_allowed'])
            for window in ('inference', 'final_inference'):
                for row in game[window]['comparisons'].values():
                    if row['p_raw'] is not None:
                        self.assertGreaterEqual(row['p_holm_joint'], row['p_raw'])


if __name__ == '__main__':
    unittest.main()
