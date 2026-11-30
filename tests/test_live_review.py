import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.fetcher import DrawRecord, save_to_csv
from src.live_review import _aggregate, _structure, daily_ledger, ledger_digest, loss_attribution
from src.recommendations import daily_freeze
from src.research.audit import digest, read_checked
from test_research import sample_history, small_config


class LiveReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.records = sample_history(40)
        self.clock = datetime(2020, 2, 10, 2, tzinfo=timezone.utc)
        self.settings = {'research': small_config(top_k=30, pick_n=10, tickets=5).to_dict(),
                         'independent_timestamp': False, 'efficiency_version': 4}
        save_to_csv(self.records, self.data / 'kl8_history.csv')

    def freeze(self, version=4):
        daily_freeze(self.data, self.records, {**self.settings, 'efficiency_version': version}, clock=lambda: self.clock)
        return self.data / f'recommendations/daily/{int(self.records[-1].issue)+1:07d}.json'

    def settle(self):
        self.records.append(DrawRecord(f'{int(self.records[-1].issue)+1:07d}', self.clock.date(), frozenset(range(1,21))))
        save_to_csv(self.records, self.data / 'kl8_history.csv')
        self.clock += timedelta(days=1)

    def stamped(self, path):
        published = datetime.fromisoformat(read_checked(path)['payload']['published_at'])
        return {'signed_at': (published + timedelta(seconds=1)).isoformat()}

    def ledger(self, limit=30):
        with patch('src.live_review.verify_timestamp', side_effect=self.stamped), \
             patch('src.recommendations.forecast_next', side_effect=AssertionError('no historical reforecast')):
            return daily_ledger(self.data, limit)

    def test_missing_and_pending_never_count_as_zero_or_trigger_generation(self):
        self.freeze(); report = self.ledger(7)
        self.assertEqual((report['eligible_periods'], report['pending_periods'], report['missing_periods']), (0,1,6))
        self.assertEqual(report['strategies'], [])
        self.assertTrue(all(s['covered_winner_count'] is None and s['zero_hit_prize'] is None
                            for s in report['rows'][0]['strategies'].values()))
        self.assertTrue(all(v is None for v in report['rows'][0]['original_fusion_loss'].values()))
        self.assertFalse(report['default_replacement_allowed']); self.assertIsNone(report['inference'])

    def test_actual_version_denominators_shared_periods_and_readonly(self):
        self.freeze(0); self.settle(); self.freeze(); self.settle(); self.freeze()
        before = {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        report = self.ledger()
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()})
        strategies = {s['name']:s for s in report['strategies']}
        self.assertEqual(strategies['fusion_adaptive']['periods'], 2)
        self.assertEqual(strategies['efficiency:model:4']['periods'], 1)
        comparison = next(p for p in report['comparisons'] if p['name'] == 'model4_minus_uniform4')
        self.assertEqual(comparison['issues'], ['2020042']); self.assertEqual(comparison['periods'], 1)
        self.assertEqual(len(report['comparisons']),10)
        step=next(s for s in report['budget_steps'] if (s['from_size'],s['to_size'])==(30,40))
        self.assertEqual(step['issues'],['2020042'])
        self.assertTrue(step['preserves_original_union_all'])
        compact = next(p for p in report['comparisons'] if p['name'] == 'compact_minus_original')
        self.assertTrue(compact['preserves_original_union_all']); self.assertEqual(compact['mean_hit_delta'], 0)
        self.assertLess(compact['total_cost_delta'], 0)
        for row in report['rows']:
            if not row['eligible_for_aggregate']:
                continue
            for item in row['strategies'].values():
                if item['prize_complete']:
                    self.assertEqual(item['zero_hit_prize'] + item['awarded_positive_prize'], item['total_prize'])

    def test_unsigned_late_or_known_outcome_excluded_but_visible(self):
        path = self.freeze(); self.settle()
        for stamp in (None, {'signed_at':'2020-02-10T13:00:00+00:00'}):
            with patch('src.live_review.verify_timestamp', return_value=stamp):
                r = daily_ledger(self.data)
            self.assertEqual(r['eligible_periods'], 0); self.assertEqual(r['excluded_settled_periods'],1)
            self.assertEqual(len(r['rows'][0]['strategies']),62)
        envelope = read_checked(path); envelope['payload']['known_outcome_at_generation'] = True
        envelope['sha256'] = digest(envelope['payload']); path.write_text(json.dumps(envelope))
        r = self.ledger()
        self.assertIn('known_outcome_or_noncausal_cutoff',r['rows'][0]['exclusion_reasons'])
        self.assertEqual(r['eligible_periods'],0)

    def test_bad_hash_history_or_timestamp_fail_closed(self):
        path = self.freeze(); self.settle()
        original = path.read_bytes(); envelope = json.loads(original)
        envelope['payload']['forecast']['variants']['fusion_adaptive']['tickets'][0][0] = 80
        path.write_text(json.dumps(envelope))
        with self.assertRaises(ValueError): self.ledger()
        path.write_bytes(original)
        self.records[0] = replace(self.records[0], numbers=frozenset(range(1,21)))
        save_to_csv(self.records,self.data/'kl8_history.csv')
        with self.assertRaises(ValueError): self.ledger()
        save_to_csv(sample_history(40)+self.records[40:],self.data/'kl8_history.csv')
        with patch('src.live_review.verify_timestamp', side_effect=ValueError('invalid TSA signature')):
            with self.assertRaises(ValueError): daily_ledger(self.data)

    def test_mismatched_draw_date_not_included(self):
        self.freeze(); self.settle()
        self.records[-1] = replace(self.records[-1], draw_date=self.records[-1].draw_date+timedelta(days=1))
        save_to_csv(self.records,self.data/'kl8_history.csv')
        report = self.ledger()
        self.assertEqual(report['eligible_periods'],0)
        self.assertIn('inferred_date_mismatch',report['rows'][0]['exclusion_reasons'])

    def test_funnel_exhaustive_disjoint_and_rescue_gain_counted_as_covered(self):
        plan = {'fusion_top_k':[1,2,3,4], 'candidate_pool':[1,2,5,6], 'tickets':[[1,5]]}
        r = loss_attribution(plan,range(1,21))
        self.assertEqual(r['covered'],[1,5]); self.assertEqual(r['candidate_not_ticketed'],[2,6])
        self.assertEqual(r['removed_by_rescue'],[3,4]); self.assertEqual(r['below_fusion_cutoff'],list(range(7,21)))
        self.assertEqual(sorted(n for numbers in r.values() for n in numbers),list(range(1,21)))
        with self.assertRaises(ValueError): loss_attribution({**plan,'tickets':[[80]]},range(1,21))

    def test_same_budget_does_not_imply_same_overlap(self):
        a = [[1,2],[3,4]]; relabelled = [[80,79],[78,77]]; repeated = [[1,2],[2,3]]
        self.assertEqual(_structure(a),_structure(relabelled))
        self.assertNotEqual(_structure(a),_structure(repeated))
        self.freeze(); self.settle()
        path = self.data/'recommendations/daily/2020041.json'; e=read_checked(path)
        t=e['payload']['efficiency']['efficiency:uniform:4']['tickets']; t[1]=t[0][:]
        e['sha256']=digest(e['payload']); path.write_text(json.dumps(e))
        r=self.ledger(); p=next(p for p in r['comparisons'] if p['name']=='model4_minus_uniform4')
        self.assertEqual(p['periods'],0)

    def test_unknown_prizes_not_zero_and_stable_digest_ignores_only_read_time(self):
        common = {'cost':8,'coverage_count':40,'covered_winner_count':10,'uniform_expected_hits':10,
                  'coverage_lift':0,'repeated_number_positions':0}
        r = _aggregate([{**common,'prize_complete':True,'total_prize':3},
                        {**common,'prize_complete':False,'total_prize':None}])
        self.assertEqual(r['total_cost'],16); self.assertEqual(r['prize_complete_periods'],1)
        self.assertEqual(r['complete_net'],-5); self.assertIsNone(r['net_profit']); self.assertIsNone(r['total_prize'])
        self.assertIsNone(r['total_zero_hit_prize']); self.assertIsNone(r['total_awarded_positive_prize'])
        split = _aggregate([{**common,'prize_complete':True,'total_prize':5,'zero_hit_prize':2,
                             'awarded_positive_prize':3,'only_zero_hit_prize':False},
                            {**common,'prize_complete':True,'total_prize':2,'zero_hit_prize':2,
                             'awarded_positive_prize':0,'only_zero_hit_prize':True}])
        self.assertEqual((split['total_prize'], split['total_awarded_positive_prize'], split['total_zero_hit_prize'],
                          split['only_zero_hit_periods']), (7, 3, 4, 1))
        with self.assertRaises(ValueError):
            _aggregate([{**common,'prize_complete':True,'total_prize':5,'zero_hit_prize':2,'awarded_positive_prize':2}])
        self.freeze(); a = self.ledger(); b = self.ledger()
        self.assertEqual(ledger_digest(a),ledger_digest(b))
        b['limit']=7; self.assertNotEqual(ledger_digest(a),ledger_digest(b))

    def test_api_bounds_and_tampering_are_visible(self):
        from src.web.review_api import router
        self.freeze(); app=FastAPI(); app.include_router(router); client=TestClient(app)
        with patch('src.web.review_api.DATA_ROOT',self.data), patch('src.live_review.verify_timestamp',side_effect=self.stamped):
            for limit in (0,121,-1):
                self.assertEqual(client.get(f'/api/recommendations/live-review?limit={limit}').status_code,422)
            r=client.get('/api/recommendations/live-review?limit=7')
            self.assertEqual(r.status_code,200); self.assertIn('content_sha256',r.json())
            with patch('src.live_review.verify_timestamp',side_effect=ValueError('bad signature')):
                self.assertEqual(client.get('/api/recommendations/live-review').status_code,409)
