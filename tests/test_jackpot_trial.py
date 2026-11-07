from datetime import timedelta
import json
from unittest.mock import patch
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import pool11_trial
from src.fetcher import DrawRecord, load_from_csv, save_to_csv
from src.jackpot_trial import directory, publish, review
from src.operations import jackpot_trial_tick
from src.research.audit import digest,read_checked
import test_pool11_trial as fixtures


class JackpotTrialTests(unittest.TestCase):
    save_config=fixtures.Pool11TrialTests.save_config

    def setUp(self):
        fixtures.Pool11TrialTests.setUp(self)
        pool11_trial.publish(self.data,clock=lambda:self.now)
        p=patch('src.jackpot_trial.verify_timestamp',side_effect=pool11_trial.verify_timestamp);p.start();self.addCleanup(p.stop)

    def freeze(self):return publish(self.data,clock=lambda:self.now)

    def test_all_eight_equal_budget_plans_are_sealed_once_with_pending_values(self):
        before={p:p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        self.assertEqual(self.freeze()['verified_rows'],8)
        report=review(self.data);self.assertEqual(report['pending_periods'],1);self.assertEqual(report['eligible_periods'],0)
        period=report['periods'][0];self.assertTrue(period['timing_eligible'])
        self.assertEqual(len(period['rows']),8)
        for row in period['rows']:
            self.assertEqual(row['summary']['bets'],11);self.assertEqual(row['summary']['cost'],22)
            self.assertIsNone(row['max_hits']);self.assertIsNone(row['top_bets']);self.assertIsNone(row['has_top'])
        self.assertTrue(all(p.read_bytes()==value for p,value in before.items()))
        frozen={p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()}
        self.now=self.now.replace(hour=13);self.assertEqual(self.freeze()['status'],'already_frozen')
        self.assertEqual(frozen,{p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()})

    def test_actual_top_is_recorded_even_when_floating_prize_is_unknown(self):
        self.freeze();r=review(self.data);ticket=r['periods'][0]['rows'][0]['tickets'][0]
        draw=set(ticket)|set([n for n in range(1,81) if n not in ticket][:10])
        self.assertEqual(len(draw),20)
        records=load_from_csv(self.data/'kl8_history.csv');records.append(DrawRecord('2020041',self.now.date(),frozenset(draw)))
        save_to_csv(records,self.data/'kl8_history.csv');r=review(self.data)
        row=r['periods'][0]['rows'][0];self.assertTrue(row['has_top']);self.assertGreaterEqual(row['top_bets'],1)
        self.assertIsNone(row['summary']['total_prize']);self.assertEqual(r['summaries'][0]['head_periods'],1)
        self.assertIsNone(r['inference']);self.assertFalse(r['head_prediction_advantage_established'])

    def test_old_or_missing_trials_are_not_reconstructed(self):
        self.assertFalse(review(self.data)['available'])
        path=pool11_trial.directory(self.data)/'2020041.json';path.unlink()
        self.assertEqual(self.freeze()['status'],'waiting_for_pool11')
        self.assertFalse(directory(self.data).exists())

    def test_unsigned_source_or_corrupt_actual_tickets_stop_the_trial(self):
        source=pool11_trial.directory(self.data)/'2020041.json';source.with_suffix('.json.tsr').unlink()
        with self.assertRaisesRegex(ValueError,'事前校验'):self.freeze()
        self.assertFalse(directory(self.data).exists())

    def test_rehashed_wrong_parent_or_tickets_are_rejected(self):
        self.freeze();path=directory(self.data)/'2020041.json';original=path.read_bytes()
        for key in ('pool11_sha256','parent_daily_sha256','plans'):
            e=json.loads(original)
            if key=='plans':e['payload'][key][0]['tickets'][0]=list(range(1,11))
            else:e['payload'][key]='invalid'
            e['sha256']=digest(e['payload']);path.write_text(json.dumps(e))
            with self.assertRaises(ValueError):review(self.data)
        path.write_bytes(original)

    def test_cutoff_and_missing_signature_cannot_be_backfilled(self):
        self.now=self.now.replace(hour=13);self.assertEqual(self.freeze()['status'],'missed_cutoff')
        self.assertFalse((directory(self.data)/'protocol.json').exists())
        self.now=self.initial_time+timedelta(seconds=10);self.freeze()
        path=directory(self.data)/'2020041.json';raw=path.read_bytes();path.with_suffix('.json.tsr').unlink()
        self.assertFalse(review(self.data)['periods'][0]['timing_eligible'])
        self.now=self.now.replace(hour=13);self.assertEqual(self.freeze()['status'],'missed_cutoff')
        self.assertEqual(path.read_bytes(),raw);self.assertFalse(path.with_suffix('.json.tsr').exists())

    def test_operations_keeps_failure_separate_from_existing_pool11_trials(self):
        before=(pool11_trial.directory(self.data)/'2020041.json').read_bytes()
        with patch('src.jackpot_trial.publish',side_effect=ValueError('unverified source')):
            self.assertEqual(jackpot_trial_tick(self.data,{'status':'already_frozen'})['status'],'failed')
        self.assertEqual((pool11_trial.directory(self.data)/'2020041.json').read_bytes(),before)
        self.assertEqual(jackpot_trial_tick(self.data,{'status':'failed'})['status'],'waiting_for_pool11')

    def test_actual_report_and_bounded_file_api(self):
        from src.web.review_api import router
        self.freeze();app=FastAPI();app.include_router(router)
        with patch('src.web.review_api.DATA_ROOT',self.data),TestClient(app) as client:
            r=client.get('/api/recommendations/jackpot-trial').json();self.assertEqual(r['study']['payload']['periods'],2007)
            self.assertEqual(len(r['periods'][0]['rows']),8)
            self.assertEqual(r['content_sha256'],review(self.data)['content_sha256'])
            self.assertEqual(r['ticket_review']['trial_content_sha256'],r['content_sha256'])
            self.assertEqual(len(r['ticket_review']['periods'][0]['rows']),8)
            self.assertIsNone(r['ticket_review']['periods'][0]['rows'][0]['tickets'][0]['hits'])
            self.assertEqual(r['deep_review']['trial_content_sha256'],r['content_sha256'])
            self.assertEqual(r['deep_review']['summaries'],[])
            self.assertIsNone(r['deep_review']['periods'][0]['rows'][0]['gap'])
            self.assertEqual(client.get(r['periods'][0]['raw_file']).status_code,200)
            self.assertEqual(client.get('/api/recommendations/jackpot-trial?limit=0').status_code,422)
            self.assertEqual(client.get('/api/recommendations/jackpot-trial/files/auth.json').status_code,404)

    def test_ahead_tsa_clock_is_waited_out_without_faking_time_or_extending_cutoff(self):
        from src.jackpot_trial import publication_clock
        start=self.now;signature=start+timedelta(milliseconds=300);later=start+timedelta(milliseconds=400)
        times=iter([start,later])
        with patch('src.jackpot_trial.time.sleep') as sleep:
            self.assertEqual(publication_clock(lambda:next(times),signature,start+timedelta(seconds=2)),later)
        sleep.assert_called_once()
        with patch('src.jackpot_trial.time.sleep'):
            with self.assertRaises(ValueError):publication_clock(lambda:start,signature,start+timedelta(seconds=2))
            times=iter([start,later])
            with self.assertRaises(ValueError):publication_clock(lambda:next(times),signature,signature)


if __name__=='__main__':unittest.main()
