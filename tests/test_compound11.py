from collections import Counter
from math import comb
import unittest
from unittest.mock import patch

from src.compound11 import (allocation_certificate, omission_weights, profile,
                            return_tickets, ticket_groups)
from src.optimizer import generate_optimized_portfolio
from src.play_math import expand_compound, expected_fixed_prize_single, settle_tickets
from src.play_plans import NumberMode, generate_compound
from src.probability import portfolio_probabilities, portfolio_top


class Compound11MathTests(unittest.TestCase):
    def setUp(self):
        self.pool = list(range(1, 12))
        self.full = expand_compound(10, self.pool)
        self.optimized = return_tickets(self.pool)

    def test_all_2048_draw_subsets_match_existing_settlement_in_both_rule_versions(self):
        denominator = comb(80, 20)
        for issue in ('2025349', '2025350'):
            for tickets in (self.full, self.optimized):
                totals = Counter()
                # Exercise the independent Python settlement path rather than
                # the closed-form omitted-number arithmetic under test.
                with patch('src.native.available', return_value=False):
                    for mask in range(1 << 11):
                        inside = {i+1 for i in range(11) if mask & (1 << i)}
                        draw = inside | set(range(12, 32-len(inside)))
                        self.assertEqual(len(draw), 20)
                        result = settle_tickets(10, draw, tickets, issue=issue)
                        ways = comb(69, 20-len(inside))
                        totals['return'] += ways*(result['prize_fixed'] >= 22)
                        totals['profit'] += ways*(result['prize_fixed'] > 22)
                        totals['any'] += ways*result['hit_any']
                        totals['top'] += ways*result['hit_top']
                        totals['fixed'] += ways*int(result['prize_fixed'])
                actual = profile(tickets, issue)
                for expected, key in [('return','fixed_break_even'),('profit','fixed_profitable'),
                                      ('any','any_prize'),('top','top_prize'),('fixed','expected_fixed_prize')]:
                    self.assertAlmostEqual(actual[key], totals[expected]/denominator, places=14)

    def test_exact_return_gain_is_the_five_hit_event_with_primary_omission_not_drawn(self):
        before, after = profile(self.full), profile(self.optimized)
        p5 = comb(11,5)*comb(69,15)/comb(80,20)
        self.assertAlmostEqual(after['fixed_break_even']-before['fixed_break_even'], p5*6/11)
        self.assertAlmostEqual(before['fixed_break_even'], .056960036075913933)
        self.assertAlmostEqual(after['fixed_break_even'], .0973675049869864)
        self.assertAlmostEqual(after['expected_fixed_prize'], 11*expected_fixed_prize_single(10))
        self.assertEqual(before['expected_fixed_prize'], after['expected_fixed_prize'])
        self.assertLess(after['top_prize'], before['top_prize'])
        self.assertLess(after['any_prize'], before['any_prize'])
        self.assertAlmostEqual(after['top_prize'], portfolio_top(self.optimized)['value'], places=16)

    def test_five_hits_can_return_24_to_33_but_not_when_the_primary_omission_is_drawn(self):
        for inside, expected in [({5,6,7,8,9},33),({2,3,4,5,6},24),({1,5,6,7,8},9)]:
            draw = inside | set(range(12,27))
            self.assertEqual(settle_tickets(10,draw,self.optimized)['prize_fixed'],expected)
            self.assertEqual(settle_tickets(10,draw,self.full)['prize_fixed'],18)

    def test_zero_hit_refund_is_separate_from_profit_and_unknown_floating_amount_stays_unknown(self):
        p = profile(self.optimized)
        self.assertAlmostEqual(p['fixed_break_even']-p['fixed_profitable'],p['refund_only'])
        self.assertEqual(p['pool_hit_outcomes'][0]['fixed_prize_min'],22)
        last = p['pool_hit_outcomes'][-1]
        self.assertEqual(last['fixed_prize_max'],0)
        self.assertEqual(last['conditional_fixed_break_even'],0)
        self.assertEqual(last['conditional_floating_return_uncertain'],1)
        self.assertAlmostEqual(p['break_even_bounds'][1]-p['break_even_bounds'][0],
                               comb(69,9)/comb(80,20),places=16)

    def test_all_integer_partitions_are_checked_and_ties_keep_four_distinct_tickets(self):
        certificate = allocation_certificate()
        self.assertEqual(certificate['partitions_checked'],55)
        self.assertEqual(certificate['weights'],[8,1,1,1])
        self.assertEqual(certificate['fixed_break_even'],profile(self.optimized)['fixed_break_even'])
        self.assertEqual(len(ticket_groups(self.optimized)),4)
        self.assertEqual([g['multiple'] for g in ticket_groups(self.optimized)],[8,1,1,1])
        self.assertEqual(sum(g['cost'] for g in ticket_groups(self.optimized)),22)

    def test_generation_preserves_the_original_pool_and_number_mode_without_outcome_input(self):
        for per_issue in (False,True):
            for issue in ('2026286','2026287'):
                name,tickets,_ = generate_optimized_portfolio(issue,44,'compound11_return',per_issue=per_issue)
                mode = NumberMode.PER_ISSUE if per_issue else NumberMode.FIXED
                original = generate_compound(10,issue,11,44,mode)
                self.assertEqual(name,'compound11_return')
                self.assertEqual(omission_weights(tickets)[0],original.compound_numbers)
                self.assertEqual(len(tickets),11)
        fixed = [generate_optimized_portfolio(issue,44,'compound11_return')[1] for issue in ('2026286','2026287')]
        self.assertEqual(*fixed)
        changing = [generate_optimized_portfolio(issue,44,'compound11_return',per_issue=True)[1] for issue in ('2026286','2026287')]
        self.assertNotEqual(*changing)

    def test_probabilities_are_exact_relabelling_invariant_and_cached_profiles_cannot_be_mutated(self):
        result = portfolio_probabilities(self.optimized,issue='2025350')
        self.assertNotIn('mc_ci95',result['any_prize'])
        shifted = [[80-n for n in ticket] for ticket in self.optimized[::-1]]
        self.assertEqual(result,portfolio_probabilities(shifted,issue='2025350'))
        p = profile(self.optimized);p['pool_hit_outcomes'][0]['fixed_prize_min']=-999
        self.assertEqual(profile(self.optimized)['pool_hit_outcomes'][0]['fixed_prize_min'],22)
        self.assertNotEqual(profile(self.full,'2025349')['expected_fixed_prize'],
                            profile(self.full,'2025350')['expected_fixed_prize'])
        self.assertAlmostEqual(sum(r['probability'] for r in p['pool_hit_outcomes']),1)

    def test_invalid_pool_or_ticket_geometry_is_rejected(self):
        for pool in (list(range(1,11)),[1]*11,[True,*range(2,12)],list(range(2,12))+[81]):
            with self.subTest(pool=pool),self.assertRaises(ValueError):return_tickets(pool)
        for tickets in (self.full[:10],[list(range(1,11))]*11,[*self.full[:10],list(range(71,81))]):
            with self.assertRaises(ValueError):profile(tickets)


class Compound11WebTests(unittest.TestCase):
    def setUp(self):
        from test_web import WebTests
        WebTests.setUp(self)

    def generate(self, **options):
        response = self.client.post('/api/plans/generate',json={'mode':'compound','pick_n':10,
            'pool_size':11,'issue':'2026287',**options})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['plan']

    def test_compound11_save_settle_restores_all_eleven_tickets(self):
        plan = self.generate(issue='2020001',auto_save=True)
        self.assertEqual(plan['cost'],22);self.assertEqual(len(plan['compound_numbers']),11)
        self.assertNotIn('compound11_comparison',plan)
        self.assertEqual(self.client.post('/api/records/settle').status_code,200)
        from test_web import WebTests
        saved = WebTests.records(self)
        self.assertEqual(len(saved),1);self.assertEqual(saved[0]['cost'],22)
        self.assertEqual(saved[0]['compound_numbers'],plan['compound_numbers'])
        from src.play_store import PlayRecord
        from src.fetcher import load_from_csv
        record = PlayRecord.from_dict(saved[0])
        draw = load_from_csv(self.draws)[0]
        expected = settle_tickets(10,draw.numbers,expand_compound(10,plan['compound_numbers']),issue=draw.issue)
        self.assertEqual(record.prize_fixed,expected['prize_fixed'])
        self.assertTrue(plan['recommendation_archive']['known_outcome_at_generation'])

    def test_missing_issue_uses_resolved_historical_rules_instead_of_current_awards(self):
        with patch('src.web.api.next_issue',return_value='2020051'):
            plan = self.generate(issue=None)
        self.assertEqual(plan['issue'],'2020051')
        self.assertEqual(plan['probabilities']['rules']['version'],'kl8_through_2025349')

if __name__ == '__main__':
    unittest.main()
