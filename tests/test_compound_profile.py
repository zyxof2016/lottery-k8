from collections import Counter
from dataclasses import replace
import unittest

from src.compound_profile import outcome, profile
from src.play_backtest import walk_forward_play
from src.play_math import expected_fixed_prize_single, settle_tickets
from src.play_plans import NumberMode, PlayMode, generate_compound
from test_research import sample_history, small_config


class CompoundProfileTests(unittest.TestCase):
    def test_every_pool_subset_matches_expanded_settlement_under_both_rules(self):
        for n, m in ((9, 10), (9, 11), (10, 11)):
            tickets = generate_compound(n, '2025350', m, 44).expanded_tickets()
            # The numbers in the deterministic pool may be arbitrary. Relabel
            # onto 1..m to independently enumerate every possible hit subset.
            pool = sorted({v for t in tickets for v in t})
            labels = {v: i+1 for i, v in enumerate(pool)}
            tickets = [[labels[v] for v in t] for t in tickets]
            for issue in ('2025349', '2025350'):
                for mask in range(1 << m):
                    hit = {v for v in range(1, m+1) if mask & (1 << (v-1))}
                    draw = hit | set(range(m+1, m+21-len(hit)))
                    expected = settle_tickets(n, draw, tickets, issue=issue)
                    actual = outcome(n, m, len(hit), issue)
                    self.assertEqual(actual['fixed_prize'], expected['prize_fixed'])
                    self.assertEqual(actual['any_prize'], expected['hit_any'])
                    self.assertEqual(actual['top_prize'], expected['hit_top'])
                    self.assertEqual(actual['floating_top_tickets'], expected['floating_top_hits'])
                    counts = Counter(str(len(set(t) & draw)) for t in tickets)
                    self.assertEqual(actual['ticket_hit_counts'], dict(counts))

    def test_probabilities_and_missing_floating_awards_are_accounted_for(self):
        from src.compound11 import profile as enumerated_profile
        for n, m in ((9, 10), (9, 11), (10, 11)):
            for issue in ('2025349', '2025350'):
                p = profile(n, m, issue)
                self.assertAlmostEqual(sum(r['probability'] for r in p['pool_hit_outcomes']), 1.)
                self.assertAlmostEqual(p['positive_hit_prize']+p['zero_hit_only'], p['any_prize']['value'])
                self.assertAlmostEqual(p['expected_fixed_prize'],
                                       p['bets']*expected_fixed_prize_single(n, issue))
                self.assertLessEqual(p['break_even_bounds'][0], p['break_even_bounds'][1])
        p = profile(10, 11, '2025350')
        independent = enumerated_profile(generate_compound(10, '2025350', 11, 44).expanded_tickets(), '2025350')
        self.assertAlmostEqual(p['any_prize']['value'], independent['any_prize'])
        self.assertAlmostEqual(p['fixed_break_even'], independent['fixed_break_even'])
        self.assertEqual(p['pool_hit_outcomes'][-1]['total_prize'], None)
        self.assertGreater(p['break_even_bounds'][1], p['break_even_bounds'][0])
        self.assertEqual([h for h in range(11) if not outcome(9, 10, h)['any_prize']], [2, 3])
        self.assertEqual([h for h in range(12) if not outcome(10, 11, h)['any_prize']], [2, 3, 4])

    def test_compound_backtest_matches_actual_tickets_and_reports_streaks(self):
        history = sample_history(65)
        for n, m in ((9, 10), (10, 11)):
            for mode in NumberMode:
                results = [settle_tickets(n, r.numbers,
                           generate_compound(n, r.issue, m, 886688, mode).expanded_tickets(), issue=r.issue)
                           for r in history]
                report = walk_forward_play(history, n, PlayMode.COMPOUND, number_mode=mode, pool_size=m)
                self.assertEqual(report.total_fixed_prize, sum(r['prize_fixed'] for r in results))
                self.assertEqual(report.any_prize_periods, sum(r['hit_any'] for r in results))
                self.assertEqual(report.top_periods, sum(r['hit_top'] for r in results))
                self.assertEqual(report.max_hits_best, max(r['max_hits'] for r in results))
                self.assertEqual(report.avg_max_hits, sum(r['max_hits'] for r in results)/len(results))
                detail = report.compound_review['full']
                self.assertEqual(detail['positive_hit_prize_periods']+detail['zero_hit_only_periods'],
                                 report.any_prize_periods)
                self.assertEqual(report.compound_review['number_mode'], mode.value)
        plan = generate_compound(10, '2020001', 11, 886688)
        missed = set(plan.compound_numbers[:2])
        outside = [n for n in range(1, 81) if n not in plan.compound_numbers]
        draws = [replace(r, numbers=frozenset(missed | set(outside[:18]))) for r in history[:3]]
        report = walk_forward_play(draws, 10, PlayMode.COMPOUND, pool_size=11)
        self.assertEqual(report.compound_review['full']['longest_no_prize_streak'], 3)

    def test_invalid_geometry_is_rejected(self):
        for n, m in ((True, 10), (9, 9.5), (0, 10), (10, 9), (9, 40)):
            with self.subTest(n=n, m=m), self.assertRaises(ValueError):
                profile(n, m)
        for hits in (-1, 12, True):
            with self.assertRaises(ValueError):
                outcome(10, 11, hits)


class CompoundResearchTests(unittest.TestCase):
    def test_current_and_future_draws_cannot_change_current_candidate_pools(self):
        from src.research.compound_accuracy import forecasts
        rows, config = sample_history(40), small_config()
        before = next(forecasts(rows, config))
        changed = [replace(r, numbers=frozenset(range(61, 81))) if i >= config.warmup else r
                   for i, r in enumerate(rows)]
        self.assertEqual(before, next(forecasts(changed, config)))
        for key, game in before['games'].items():
            n, m = map(int, key.split(':'))
            for pool in game['pools'].values():
                self.assertEqual(len(pool), m)
                self.assertEqual(len(set(pool)), m)
            self.assertLess(before['data_cutoff'], before['issue'])

    def test_all_candidates_games_and_windows_share_multiplicity_correction(self):
        from src.research.compound_accuracy import CANDIDATES, evaluate
        report = evaluate(sample_history(48), small_config())
        self.assertEqual(report['joint_comparisons'], 48)
        self.assertFalse(report['default_replacement_allowed'])
        self.assertEqual(report['periods'], 18)
        for game in report['games'].values():
            self.assertEqual(set(game['eligible_for_future_confirmation']), set(CANDIDATES))
            for stats in (game['inference'], game['final_inference']):
                for row in stats['comparisons'].values():
                    if row['p_raw'] is not None:
                        self.assertGreaterEqual(row['p_holm_joint'], row['p_raw'])


class CompoundProfileWebTests(unittest.TestCase):
    def setUp(self):
        from test_web import WebTests
        WebTests.setUp(self)

    def test_complete_compounds_use_exact_probabilities_and_keep_all_bets_when_saved(self):
        for n, m, bets in ((9, 10, 10), (10, 11, 11)):
            response = self.client.post('/api/plans/generate', json={'mode': 'compound',
                'pick_n': n, 'pool_size': m, 'number_mode': 'per_issue', 'issue': '2020051', 'auto_save': True})
            self.assertEqual(response.status_code, 200, response.text)
            plan = response.json()['plan']
            self.assertEqual(plan['number_mode'], 'per_issue')
            self.assertEqual((len(plan['compound_numbers']), plan['bet_count'], plan['cost']), (m, bets, bets*2))
            self.assertEqual(plan['probabilities']['any_prize']['method'], 'exact_complete_compound_hypergeometric')
            self.assertNotIn('mc_ci95', plan['probabilities']['any_prize'])
            from src.play_store import load_play
            record = next(r for r in load_play(self.store) if r.id == plan['saved_record_id'])
            from src.recommendations import expanded
            self.assertEqual(len(expanded(record.to_dict())), bets)
            self.assertEqual(record.compound_numbers, plan['compound_numbers'])

    def test_backtest_returns_compound_diagnostics_and_validates_number_mode(self):
        payload = {'mode': 'compound', 'pick_n': 9, 'pool_size': 10, 'number_mode': 'per_issue'}
        response = self.client.post('/api/backtest/custom', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()['report']
        self.assertEqual(report['number_mode'], 'per_issue')
        self.assertEqual((report['first_issue'], report['last_issue']), ('2020001', '2020050'))
        self.assertEqual(report['compound_review']['full']['periods'], 50)
        self.assertEqual(self.client.post('/api/backtest/custom', json={**payload, 'number_mode': 'invalid'}).status_code, 400)


if __name__ == '__main__':
    unittest.main()
