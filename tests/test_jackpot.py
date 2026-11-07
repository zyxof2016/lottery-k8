from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
import hashlib
import unittest

from src.jackpot import NAME, certificate, comparison, generate, layout, observation
from src.probability import portfolio_top
from src.research.audit import read_checked


class JackpotTests(unittest.TestCase):
    def test_geometry_uses_11_distinct_tickets_and_balances_all_80_numbers(self):
        for issue,seed in [('2026292',886688),('2026293',4),('2030001',0)]:
            tickets=generate(issue,seed);cert=certificate(tickets)
            self.assertEqual(len({tuple(t) for t in tickets}),11)
            self.assertEqual(Counter(Counter(n for t in tickets for n in t).values()),{1:50,2:30})
            self.assertGreaterEqual(min(len(set(a)|set(b)|set(c)) for a,b,c in combinations(tickets,3)),27)
            self.assertEqual(cert['pair_overlap_counts'],{'0':25,'1':30})
        original=layout();generate('2026292');self.assertEqual(layout(),original)

    def test_closed_form_matches_independent_generic_inclusion_exclusion_and_union_bound(self):
        tickets=generate('2026292');c=certificate(tickets);d=comb(80,20)
        expected=(11*comb(70,10)-1855)/d
        self.assertAlmostEqual(c['top_probability'],expected,places=20)
        self.assertAlmostEqual(portfolio_top(tickets)['value'],expected,places=20)
        self.assertEqual(int(c['numerator']),11*comb(70,10)-1855)
        self.assertEqual(int(c['upper_bound_gap_numerator']),1855)
        self.assertLess(c['relative_gap_to_upper_bound'],4.3e-10)
        self.assertLess(c['top_probability'],11*comb(20,10)/comb(80,10))
        self.assertFalse(c['global_optimum_claimed'])

    def test_fixed_mode_is_stable_and_per_issue_mode_does_not_use_outcomes(self):
        self.assertEqual(generate('2026292',per_issue=False),generate('2026293',per_issue=False))
        self.assertNotEqual(generate('2026292'),generate('2026293'))
        self.assertEqual(certificate(generate('2026292'))['top_probability'],certificate(generate('2026293'))['top_probability'])
        for issue,seed in [('bad',1),('2026292',True)]:
            with self.assertRaises(ValueError):generate(issue,seed)

    def test_wrong_or_duplicate_ticket_geometry_cannot_receive_the_certificate(self):
        tickets=generate('2026292')
        for bad in [tickets[:10],[tickets[0]]*11,[[1]*10]*11]:
            with self.assertRaises(ValueError):certificate(bad)
        from src.play_math import expand_compound
        with self.assertRaises(ValueError):certificate(expand_compound(10,list(range(1,12))))

    def test_two_simultaneous_top_tickets_are_counted_without_any_third(self):
        tickets=generate('2026292');a,b=next((a,b) for a,b in combinations(tickets,2) if len(set(a)&set(b))==1)
        pool=set(a)|set(b);draw=pool|{next(n for n in range(1,81) if n not in pool)}
        r=observation(tickets,draw)
        self.assertEqual(r['top_bets'],2);self.assertEqual(r['distinct_top_tickets'],2)
        self.assertEqual(r['distance_to_top'],0);self.assertTrue(r['has_top'])
        self.assertIsNone(observation(tickets)['has_top'])
        near=observation([list(range(1,11))],set(range(1,10))|set(range(21,32)))
        self.assertEqual(near['max_hits'],9);self.assertFalse(near['has_top'])

    def test_same_cost_comparison_keeps_existing_spread_and_does_not_claim_its_large_improvement(self):
        r=comparison('2026292')
        self.assertTrue(all(row['cost']==22 for row in r['rows']))
        self.assertEqual([row['distinct_tickets'] for row in r['rows']],[4,11,11,11])
        self.assertAlmostEqual(r['relative_to_recovery'],3.08,places=7)
        self.assertGreater(r['relative_to_compound'],1.14)
        self.assertLess(r['relative_to_legacy_spread'],1.000001)

    def test_sealed_historical_report_is_source_bound_and_never_promotes_near_misses(self):
        e=read_checked(Path('src/web/static/research/jackpot-v1.json'));p=e['payload']
        self.assertEqual(p['periods'],2007);self.assertEqual(len(p['strategies']),10)
        self.assertTrue(all(r['head_periods']==0 for r in p['strategies'].values()))
        self.assertIsNone(p['inference']);self.assertFalse(p['head_prediction_advantage_established'])
        for name,sha in p['source'].items():self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),sha)


if __name__=='__main__':unittest.main()
