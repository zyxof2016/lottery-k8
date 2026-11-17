from copy import deepcopy
from math import comb, fsum
import unittest

from src.jackpot import generate, observation
from src.jackpot_diagnostics import deep_review, max_hits_reference
from src.play_math import expand_compound
from src.probability import portfolio_top
from src.recommendations import review_tickets
from src.research.audit import digest


class JackpotDiagnosticsTests(unittest.TestCase):
    def period(self, issue, draw=None, *, eligible=True, tickets=None):
        tickets = generate(issue) if tickets is None else tickets
        summary = review_tickets(tickets, draw, issue=issue)['summary']
        row = {'key': 'frozen', 'label': '原冻结方案', 'tickets': tickets, 'summary': summary,
               **observation(tickets, draw), 'distinct_tickets': len({tuple(t) for t in tickets}),
               'uniform_top_probability': portfolio_top(tickets)['value']}
        return {'issue': issue, 'status': 'pending' if draw is None else 'settled',
                'eligible': draw is not None and eligible, 'source_sha256': 'source:'+issue, 'rows': [row]}

    def report(self, periods):
        report = {'periods': periods}
        return {**report, 'content_sha256': digest(report)}

    def test_full_eleven_pool_reference_is_exact_and_duplicates_do_not_get_independent_chances(self):
        full = expand_compound(10, list(range(1, 12)))
        ref = max_hits_reference(full)
        mean = fsum(min(h, 10)*comb(11, h)*comb(69, 20-h)/comb(80, 20) for h in range(12))
        self.assertAlmostEqual(ref['mean_max_hits'], mean)
        self.assertEqual(ref['method'], 'exact_hypergeometric_full_11_pool')
        self.assertIsNone(ref['samples'])
        repeated = max_hits_reference([list(range(1, 11))]*11)
        self.assertLess(abs(repeated['mean_max_hits']-2.5), .04)
        self.assertFalse(repeated['rare_head_probability_estimated_by_simulation'])

    def test_relabeling_preserves_entire_reference_and_rare_events_do_not_get_zero_simulation_odds(self):
        tickets = generate('2026293')
        self.assertEqual(max_hits_reference(tickets, 4),
                         max_hits_reference([[81-n for n in t] for t in tickets], 4))
        for observed in (8, 9, 10):
            ref = max_hits_reference(tickets, observed)
            self.assertIsNone(ref['uniform_fraction_at_most_observed'])
            self.assertIsNone(ref['cdf_mc_standard_error'])

    def test_gap_separates_pool_and_ticket_assembly_without_rewriting_tickets(self):
        draw = set(range(1, 21))
        full = expand_compound(10, list(range(1, 4))+list(range(21, 29)))
        report = self.report([self.period('2026293', draw, tickets=full)])
        before = deepcopy(report)
        result = deep_review(report)
        gap = result['periods'][0]['rows'][0]['gap']
        self.assertEqual((gap['pool_shortfall'], gap['assembly_shortfall'], gap['total_shortfall']), (7, 0, 7))
        wide = deep_review(self.report([self.period('2026293', draw)]))['periods'][0]['rows'][0]['gap']
        self.assertEqual(wide['pool_shortfall'], 0)
        self.assertEqual(wide['assembly_shortfall'], wide['total_shortfall'])
        self.assertEqual(before, report)
        self.assertEqual(result['trial_content_sha256'], report['content_sha256'])
        self.assertEqual(result['content_sha256'], digest({k: v for k, v in result.items() if k != 'content_sha256'}))

    def test_pending_and_excluded_draws_do_not_count_as_losses_and_trace_is_chronological(self):
        draw = set(range(1, 21))
        report = self.report([self.period('2026294'), self.period('2026293', draw),
                              self.period('2026292', draw), self.period('2026291', draw, eligible=False)])
        result = deep_review(report)
        s = result['summaries'][0]
        self.assertEqual(s['issues'], ['2026292', '2026293'])
        self.assertEqual(s['total_cost'], 44)
        self.assertEqual(s['periods'], 2)
        self.assertIsNone(result['periods'][0]['rows'][0]['gap'])
        self.assertEqual(s['total_prize'], sum(p['rows'][0]['summary']['total_prize'] for p in report['periods'][1:3]))
        self.assertAlmostEqual(s['uniform_zero_head_probability'], (1-report['periods'][1]['rows'][0]['uniform_top_probability'])**2)
        self.assertFalse(result['model_replacement_allowed'])

    def test_drawdown_uses_prior_peak_including_initial_zero_and_streaks_reset_after_profit(self):
        periods = [self.period(str(i), set(range(1, 21))) for i in (2026291, 2026292, 2026293)]
        for period, prize in zip(periods, (3., 80., 0.)):
            period['rows'][0]['summary'].update(total_prize=prize, net_profit=prize-22,
                                                prize_complete=True, break_even=prize>=22)
        s = deep_review(self.report(periods))['summaries'][0]
        self.assertEqual([r['cumulative_net'] for r in s['trace']], [-19., 39., 17.])
        self.assertEqual(s['maximum_drawdown'], 22.)
        self.assertEqual(s['net_profit'], 17.)
        self.assertEqual(s['longest_known_loss_streak'], 1)
        self.assertEqual(s['break_even_periods'], 1)

    def test_unknown_floating_award_keeps_cumulative_prize_net_and_drawdown_unknown(self):
        tickets = generate('2026292')
        draw = set(tickets[0])
        draw.update(n for n in range(1, 81) if n not in draw and len(draw) < 20)
        unknown = self.period('2026292', draw, tickets=tickets)
        known = self.period('2026293', set(range(1, 21)))
        s = deep_review(self.report([known, unknown]))['summaries'][0]
        self.assertEqual(s['complete_prize_periods'], 1)
        self.assertEqual(s['total_cost'], 44)
        for key in ('total_prize', 'net_profit', 'maximum_drawdown'):
            self.assertIsNone(s[key])
        self.assertEqual([r['cumulative_net'] for r in s['trace']], [None, None])

    def test_bad_gap_or_missing_candidate_is_rejected_and_empty_trial_stays_empty(self):
        period = self.period('2026292', set(range(1, 21)))
        period['rows'][0]['distance_to_top'] = 99
        with self.assertRaises(ValueError):
            deep_review(self.report([period]))
        p1 = self.period('2026292', set(range(1, 21)))
        p2 = self.period('2026293', set(range(1, 21)))
        p2['rows'][0]['key'] = 'different'
        with self.assertRaises(ValueError):
            deep_review(self.report([p1, p2]))
        self.assertEqual(deep_review({'periods': []})['summaries'], [])

    def test_cumulative_split_separates_zero_hit_consolation_and_rejects_a_gap(self):
        periods = [self.period(issue, set(range(1, 21))) for issue in ('2026292', '2026293')]
        bare = deep_review(self.report(periods))['summaries'][0]
        self.assertIsNone(bare['zero_hit_prize'])
        self.assertIsNone(bare['awarded_positive_prize'])
        self.assertIsNone(bare['positive_break_even_periods'])
        self.assertIsNone(bare['consolation_break_even_periods'])
        splits = {}
        for period, zero in zip(periods, (4., 0.)):
            row = period['rows'][0]
            prize = row['summary']['total_prize']
            splits[period['issue']] = {row['key']: {
                'known': True, 'zero_hit_prize': zero, 'awarded_positive_prize': prize - zero,
                'only_zero_hit_prize': prize > 0 and prize == zero}}
        summary = deep_review(self.report(periods), splits)['summaries'][0]
        self.assertEqual(summary['zero_hit_prize'], 4.)
        self.assertEqual(summary['awarded_positive_prize'], summary['total_prize'] - 4.)
        self.assertEqual(summary['only_zero_hit_periods'], int(periods[0]['rows'][0]['summary']['total_prize'] == 4.))
        splits['2026293'][periods[1]['rows'][0]['key']]['awarded_positive_prize'] += 1
        with self.assertRaises(ValueError):
            deep_review(self.report(periods), splits)

    def test_break_even_funded_only_by_zero_hit_consolation_is_not_a_positive_recovery(self):
        periods = [self.period(issue, set(range(1, 21))) for issue in ('2026292', '2026293', '2026294')]
        splits = {}
        for period, prize, zero in zip(periods, (80., 22., 3.), (4., 22., 2.)):
            period['rows'][0]['summary'].update(total_prize=prize, net_profit=prize-22, prize_complete=True,
                                                break_even=prize >= 22, profitable=prize > 22)
            splits[period['issue']] = {period['rows'][0]['key']: {
                'known': True, 'zero_hit_prize': zero, 'awarded_positive_prize': prize-zero,
                'only_zero_hit_prize': prize == zero}}
        summary = deep_review(self.report(periods), splits)['summaries'][0]
        self.assertEqual(summary['break_even_periods'], 2)
        self.assertEqual(summary['positive_break_even_periods'], 1)
        self.assertEqual(summary['consolation_break_even_periods'], 1)
