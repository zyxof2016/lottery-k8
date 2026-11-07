import tempfile
import unittest
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from math import comb, fsum
from pathlib import Path
from unittest.mock import patch

from src.concentration import dispersion_review, exact_portfolio, pair_wheel
from src.efficiency import efficiency_plans
from src.fetcher import save_to_csv
from src.play_math import expected_fixed_prize_single
from src.prizes import fixed_table, floating_plays
from src.recommendations import daily_freeze, issue_detail, review_tickets
from src.research.audit import read_checked
from src.research.efficiency import evaluate
from src.research.engine import forecast_next
from test_research import sample_history, small_config


class ConcentrationTests(unittest.TestCase):
    def test_newest_report_is_verified_without_silent_fallback(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.research.audit import write_new
        from src.web.review_api import router
        app=FastAPI();app.include_router(router)
        with tempfile.TemporaryDirectory() as tmp,patch('src.web.review_api.DATA_ROOT',Path(tmp)):
            root=Path(tmp);write_new(root/'efficiency/report-v2.json',{'schema_version':2})
            path=root/'efficiency/report-v3.json';write_new(path,{'schema_version':3})
            client=TestClient(app)
            self.assertEqual(client.get('/api/recommendations/efficiency').json()['payload']['schema_version'],3)
            path.write_text(path.read_text().replace('"schema_version":3','"schema_version":4'))
            self.assertEqual(client.get('/api/recommendations/efficiency').status_code,409)

    def test_exact_cell_enumeration_matches_independent_subset_enumeration(self):
        # Mixed plays, duplicate tickets, zero-hit prizes, old/current floating tiers.
        for tickets in (pair_wheel(range(1,7)), [[1,2,3,4],[1,2,3,4],[1,5,6]],
                        [list(range(1,10)),list(range(1,11))], [list(range(1,8))]):
            union=sorted({n for t in tickets for n in t})
            for issue in ('2025349','2025350'):
                result=exact_portfolio(tickets,issue=issue)
                any_terms, break_terms, prize_terms = [], [], []
                for h in range(len(union)+1):
                    for subset in combinations(union,h):
                        hits=[len(set(t)&set(subset)) for t in tickets]
                        prize=sum(fixed_table(issue)[len(t)].get(k,0) for t,k in zip(tickets,hits))
                        won=any(fixed_table(issue)[len(t)].get(k,0)>0 or
                                (len(t) in floating_plays(issue) and k==len(t)) for t,k in zip(tickets,hits))
                        weight=comb(80-len(union),20-h)/comb(80,20)
                        any_terms.append(weight*won);break_terms.append(weight*(prize>=2*len(tickets)))
                        prize_terms.append(weight*prize)
                self.assertAlmostEqual(result['any_prize'],fsum(any_terms),places=12)
                self.assertAlmostEqual(result['fixed_break_even'],fsum(break_terms),places=12)
                self.assertAlmostEqual(result['expected_fixed_prize'],fsum(prize_terms),places=9)
                self.assertAlmostEqual(sum(result['max_ticket_hits_pmf']),1.)
                self.assertAlmostEqual(sum(r['pool_probability'] for r in result['conditional']),1.)

    def test_wheel_tradeoff_and_conditional_floor_hold_for_every_subset(self):
        wheel=pair_wheel(range(1,7));concentrated=exact_portfolio(wheel)
        disjoint=exact_portfolio([list(range(i,i+4)) for i in (1,5,9)])
        self.assertGreater(concentrated['fixed_break_even'],disjoint['fixed_break_even'])
        self.assertLess(concentrated['any_prize'],disjoint['any_prize'])
        self.assertAlmostEqual(concentrated['expected_fixed_prize'],3*expected_fixed_prize_single(4))
        self.assertAlmostEqual(concentrated['expected_fixed_net'],disjoint['expected_fixed_net'])
        for h in range(3,7):
            for subset in combinations(range(1,7),h):
                prize=sum(fixed_table()[4].get(len(set(t)&set(subset)),0) for t in wheel)
                self.assertGreaterEqual(prize,8.)
        self.assertEqual(set(Counter(n for t in wheel for n in t).values()),{2})
        for bad in ([1]*6,list(range(6)),[1,2,3,4,5],[True,2,3,4,5,6]):
            with self.assertRaises(ValueError):pair_wheel(bad)
        self.assertFalse(exact_portfolio([list(range(i,i+10)) for i in (1,11,21)])['available'])

    def test_dispersion_accounts_for_hits_without_treating_zero_hit_prize_as_miss(self):
        tickets=[[1,21,22,23],[2,24,25,26],[27,28,29,30],list(range(31,38))]
        review=review_tickets(tickets,range(1,21))
        result=dispersion_review(review['tickets'],range(1,21))
        self.assertEqual(result['covered_winners_without_prize'],[1,2])
        self.assertEqual(result['winning_number_positions'],2)
        self.assertEqual(result['winning_positions_in_losing_bets'],2)
        self.assertEqual(result['best_ticket_share_of_covered'],.5)
        self.assertEqual(result['status'],'has_prize') # select seven: zero hits pays 2
        self.assertIsNone(dispersion_review(review_tickets(tickets)['tickets'],None)['winning_number_positions'])

    def test_profiles_replay_and_no_future_leak(self):
        records=sample_history(36);config=small_config(bootstrap_repeats=199)
        forecast=forecast_next(records[:30],records[30].issue,config)
        plans=efficiency_plans(forecast,config.seed,3)
        self.assertEqual(len(plans),15)
        for name,old in efficiency_plans(forecast,config.seed,2).items():
            self.assertEqual(plans[name]['tickets'],old['tickets'])
        altered=records[:30]+[type(r)(r.issue,r.draw_date,frozenset(range(61,81))) for r in records[30:]]
        a=evaluate(records,config,version=3);b=evaluate(altered,config,version=3)
        self.assertEqual(a['structure_theory'],b['structure_theory'])
        self.assertEqual(len(a['strategies']),16)
        self.assertEqual(a['inference']['family_size'],63)
        self.assertEqual(a['strategies']['efficiency:wheel4:uniform']['mean']['coverage'],6)
        self.assertEqual(a['strategies']['efficiency:wheel4:model']['mean']['repeated_positions'],6)
        # Independent forecast excludes all altered outcomes when selecting the first OOS bets.
        self.assertEqual(plans,efficiency_plans(forecast_next(altered[:30],altered[30].issue,config),config.seed,3))

    def test_future_freeze_and_read_time_diagnostics_preserve_old_files(self):
        records=sample_history(40);config=small_config();now=datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records,root/'kl8_history.csv')
            settings={'research':config.to_dict(),'efficiency_version':3}
            self.assertEqual(daily_freeze(root,records,settings,clock=lambda:now)['strategies'],54)
            path=root/'recommendations/daily/2020041.json';before=path.read_bytes()
            self.assertEqual(len(read_checked(path)['payload']['efficiency']),15)
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('read cannot reforecast')):
                data=issue_detail(root,'2020041',strategy='efficiency:wheel4:uniform')
                self.assertEqual(data['structure']['coverage'],6)
                self.assertEqual(data['dispersion']['status'],'pending')
                self.assertEqual(daily_freeze(root,records,{'research':config.to_dict(),'efficiency_version':1},clock=lambda:now)['status'],'already_frozen')
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':
    unittest.main()
