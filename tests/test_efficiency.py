import json
import math
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.efficiency import compact_preview, efficiency_plans, partition_cover
from src.recommendations import archive_review, daily_freeze
from src.research.audit import read_checked
from src.research.efficiency import evaluate
from src.research.engine import forecast_next, rolling_forecasts
from test_research import sample_history, small_config


class EfficiencyTests(unittest.TestCase):
    def test_report_api_refuses_tampering_and_handles_missing_report(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from src.research.audit import write_new
        from src.web.review_api import router
        app=FastAPI(); app.include_router(router)
        with tempfile.TemporaryDirectory() as tmp, patch('src.web.review_api.DATA_ROOT',Path(tmp)):
            client=TestClient(app)
            self.assertEqual(client.get('/api/recommendations/efficiency').json(),{'available':False})
            path=Path(tmp)/'efficiency/report-v1.json'
            write_new(path,{'periods':42})
            self.assertEqual(client.get('/api/recommendations/efficiency').json()['payload']['periods'],42)
            data=json.loads(path.read_text()); data['payload']['periods']=43
            path.write_text(json.dumps(data))
            self.assertEqual(client.get('/api/recommendations/efficiency').status_code,409)

    def test_partition_attains_bet_lower_bound_and_exact_union_all_pool_sizes(self):
        for pick in range(1, 11):
            for size in range(pick, 81):
                pool = list(range(1, size+1))
                tickets = partition_cover(pool, pick)
                self.assertEqual(len(tickets), math.ceil(size/pick))
                self.assertEqual(set(n for t in tickets for n in t), set(pool))
                self.assertTrue(all(len(t)==len(set(t))==pick for t in tickets))
                self.assertEqual(len({tuple(t) for t in tickets}), len(tickets))
                if size%pick == 0:
                    self.assertTrue(all(c==1 for c in Counter(n for t in tickets for n in t).values()))

    def test_bad_inputs_rejected(self):
        for pool,pick in [([1,1],1), ([0,1],1), ([1,81],1), ([True],1), ([1],2), ([1],0)]:
            with self.assertRaises(ValueError): partition_cover(pool,pick)

    def test_current_and_future_outcomes_cannot_change_selected_profiles(self):
        records=sample_history(); config=small_config()
        changed=[replace(r,numbers=frozenset(range(61,81))) if i>=config.warmup else r for i,r in enumerate(records)]
        a=next(rolling_forecasts(records,config)); b=next(rolling_forecasts(changed,config))
        self.assertEqual(efficiency_plans(a,config.seed),efficiency_plans(b,config.seed))
        profiles=efficiency_plans(a,config.seed)
        for budget in (2,3,4,5):
            for basis in ('model','uniform'):
                ts=profiles[f'efficiency:{basis}:{budget}']['tickets']
                self.assertEqual(len(ts),budget)
                self.assertEqual(len({n for t in ts for n in t}),10*budget)
        self.assertEqual({n for t in profiles['efficiency:compact']['tickets'] for n in t},
                         set(a['variants']['fusion_adaptive']['final_union']))

    def test_compact_preview_keeps_covered_winners_but_changes_prize(self):
        original=[list(range(1,11))]*5
        preview=compact_preview(original,range(1,21))
        self.assertFalse(preview['actual_recommendation'])
        self.assertEqual(preview['kind'],'post_draw_structural_replay')
        self.assertEqual(preview['summary']['covered_winner_count'],10)
        self.assertEqual(preview['summary']['floating_top_tickets'],1)
        self.assertEqual(preview['saved_bets'],4)
        self.assertIsNone(compact_preview([list(range(1,11)),list(range(11,21))]))
        self.assertIsNone(compact_preview([[1,2],[1,2,3]]))

    def test_replay_matches_independent_prior_only_forecast_and_uniform_expectation(self):
        records=sample_history(36); config=small_config(bootstrap_repeats=199)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl.gz'
            report=evaluate(records,config,path,version=1)
            import gzip
            entries=[json.loads(line) for line in gzip.open(path,'rt')]
        self.assertEqual(report['periods'],6)
        self.assertEqual(report['inference']['family_size'],28)
        forecast=forecast_next(records[:config.warmup],records[config.warmup].issue,config)
        self.assertEqual(entries[0]['tickets']['efficiency:model:3'],
                         efficiency_plans(forecast,config.seed)['efficiency:model:3']['tickets'])
        for entry in entries:
            self.assertLess(entry['data_cutoff'],entry['issue'])
            for b in (2,3,4,5):
                for basis in ('model','uniform'):
                    r=entry['observations'][f'efficiency:{basis}:{b}']
                    self.assertEqual(r['uniform_expected_hits'],b*2.5)
                    self.assertEqual(r['repeated_positions'],0)

    def test_future_freeze_adds_profiles_and_old_freeze_is_never_rewritten(self):
        from datetime import datetime,timezone
        from src.fetcher import DrawRecord
        records=sample_history(40); config=small_config()
        now=datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); settings={'research':config.to_dict(),'efficiency_version':1}
            result=daily_freeze(root,records,settings,clock=lambda:now)
            self.assertEqual(result['strategies'],48)
            path=root/'recommendations/daily/2020041.json'
            original=path.read_bytes(); payload=read_checked(path)['payload']
            review=archive_review(payload,DrawRecord('2020041',now.date(),frozenset(range(1,21))),'sha')
            self.assertEqual(len(review['strategies']),48)
            self.assertEqual(len(review['strategies']['efficiency:model:5']['summary']['unique_numbers']),50)
            review_rows=review['strategies']['efficiency:model:5']['numbers']
            self.assertTrue(all(r['reason']=='ticketed' and r['in_candidate_pool'] for r in review_rows if r['ticket_exposure']))
            settings['efficiency_version']=0
            self.assertEqual(daily_freeze(root,records,settings,clock=lambda:now)['status'],'already_frozen')
            self.assertEqual(path.read_bytes(),original)
