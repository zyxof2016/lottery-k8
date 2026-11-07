from datetime import timedelta
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.fetcher import DrawRecord, load_from_csv, save_to_csv
from src.operations import pool11_trial_tick
from src.pool11_trial import POLICY, candidates, directory, publish, review
from src.research.audit import digest, read_checked
from src.trial_automation import trial_tick
import test_trial_automation as fixtures


class Pool11TrialTests(unittest.TestCase):
    save_config = fixtures.TrialAutomationTests.save_config

    def setUp(self):
        fixtures.TrialAutomationTests.setUp(self)
        trial_tick(self.data, clock=lambda: self.now)
        self.initial_time = self.now
        (self.data/'recommendations/daily/2020041.json.tsr').write_bytes(b'fixture signed bytes')
        def token(path, *args):
            if path.name == 'research-trials.json':
                return {'signed_at': (self.initial_time-timedelta(seconds=1)).isoformat()}
            if not path.with_suffix(path.suffix+'.tsr').exists():
                return None
            payload = read_checked(path)['payload']
            from src.research.audit import aware_time
            return {'signed_at': (aware_time(payload['published_at'])+timedelta(seconds=1)).isoformat()}
        def stamp(path, *args):
            path.with_suffix(path.suffix+'.tsr').write_bytes(b'fixture signed bytes')
            self.now += timedelta(seconds=2)
            return token(path), None
        for name in ('src.pool11_trial.verify_timestamp', 'src.research.timestamp.verify_timestamp'):
            p = patch(name, side_effect=token);p.start();self.addCleanup(p.stop)
        p = patch('scripts.freeze_ticket_trial.publication_stamp', side_effect=stamp);p.start();self.addCleanup(p.stop)

    def freeze(self):
        return publish(self.data, clock=lambda: self.now)

    def test_six_same_budget_candidates_are_signed_once_and_old_inputs_are_untouched(self):
        original = {p:p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        self.assertEqual(self.freeze()['verified_rows'],6)
        report = review(self.data);period = report['periods'][0]
        self.assertTrue(period['timing_eligible']);self.assertFalse(period['eligible'])
        self.assertEqual(report['pending_periods'],1);self.assertEqual(report['eligible_periods'],0)
        self.assertEqual([r['key'] for r in period['rows']],POLICY['candidates'])
        for row in period['rows']:
            self.assertEqual(row['summary']['coverage_count'],11)
            self.assertEqual(row['summary']['cost'],22)
            self.assertIsNone(row['pool_hits']);self.assertIsNone(row['summary']['net_profit'])
        self.assertTrue(all(p.read_bytes()==raw for p,raw in original.items()))
        before={p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()}
        self.now=self.now.replace(hour=13)
        self.assertEqual(self.freeze()['status'],'already_frozen')
        self.assertEqual(before,{p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()})

    def test_no_existing_trial_means_no_reconstructed_history(self):
        report = review(self.data)
        self.assertFalse(report['available']);self.assertEqual(report['periods'],[])
        self.assertFalse(directory(self.data).exists())

    def test_settlement_compares_actual_common_period_and_keeps_equal_budget(self):
        self.freeze();records=load_from_csv(self.data/'kl8_history.csv')
        records.append(DrawRecord('2020041',self.now.date(),frozenset(range(1,21))))
        save_to_csv(records,self.data/'kl8_history.csv')
        before={p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()}
        report=review(self.data);self.assertEqual(report['eligible_periods'],1)
        period=report['periods'][0];base=period['rows'][0]
        for row,summary in zip(period['rows'],report['summaries']):
            self.assertEqual(row['pool_hits'],len(set(row['pool_numbers'])&set(range(1,21))))
            self.assertEqual(summary['mean_hit_delta'],row['pool_hits']-base['pool_hits'])
            self.assertEqual(summary['issues'],['2020041']);self.assertEqual(summary['periods'],1)
        self.assertIsNone(report['inference']);self.assertFalse(report['default_replacement_allowed'])
        self.assertEqual(before,{p:p.read_bytes() for p in directory(self.data).rglob('*') if p.is_file()})

    def test_resigned_wrong_pool_or_parent_is_rejected(self):
        self.freeze();path=directory(self.data)/'2020041.json';original=path.read_bytes()
        for field in ('candidates','model_sha256','protocol_sha256','data_cutoff'):
            e=json.loads(original)
            if field=='candidates':e['payload'][field][1]['tickets'][0]=list(range(1,11))
            else:e['payload'][field]='invalid'
            e['sha256']=digest(e['payload']);path.write_text(json.dumps(e))
            with self.assertRaises(ValueError):review(self.data)
        path.write_bytes(original)

    def test_invalid_parent_or_unknown_model_source_never_publishes(self):
        path=self.data/'research_runs/number-model-trial-v1/2020041.json'
        e=read_checked(path);e['payload']['candidate_source']['src/number_predictor.py']='a'*64
        e['sha256']=digest(e['payload']);path.write_text(json.dumps(e))
        with self.assertRaisesRegex(ValueError,'来源'):self.freeze()
        self.assertFalse(directory(self.data).exists())

    def test_unsigned_parent_and_unsigned_config_are_rejected_before_publication(self):
        path=self.data/'recommendations/daily/2020041.json'
        path.with_suffix('.json.tsr').unlink()
        with self.assertRaisesRegex(ValueError,'事前签署'):self.freeze()
        with patch('src.pool11_trial.verify_timestamp',return_value=None):
            with self.assertRaisesRegex(ValueError,'研究配置'):self.freeze()
        self.assertFalse(directory(self.data).exists())

    def test_missing_trial_signature_is_excluded_and_never_backfilled_after_cutoff(self):
        self.freeze();path=directory(self.data)/'2020041.json';raw=path.read_bytes()
        path.with_suffix('.json.tsr').unlink()
        self.assertFalse(review(self.data)['periods'][0]['timing_eligible'])
        self.now=self.now.replace(hour=13)
        self.assertEqual(self.freeze()['status'],'missed_cutoff')
        self.assertEqual(path.read_bytes(),raw);self.assertFalse(path.with_suffix('.json.tsr').exists())

    def test_protocol_cannot_start_after_deadline_or_change_in_place(self):
        self.now=self.now.replace(hour=13)
        self.assertEqual(self.freeze()['status'],'missed_cutoff')
        self.assertFalse((directory(self.data)/'protocol.json').exists())
        self.now=self.initial_time;self.freeze()
        # A source change must stop the next new period under this version.
        path=directory(self.data)/'2020041.json';path.unlink();path.with_suffix('.json.tsr').unlink()
        from src.pool11_trial import source_hashes
        changed={**source_hashes(),'src/pool11_trial.py':'a'*64}
        with patch('src.pool11_trial.source_hashes',return_value=changed):
            with self.assertRaisesRegex(ValueError,'实现或规则'):self.freeze()

    def test_waiting_and_disabled_states_do_not_invent_pools(self):
        self.config['enabled']=False;self.save_config()
        self.assertEqual(self.freeze()['status'],'unconfigured')
        self.config['enabled']=True;self.save_config()
        (self.data/'research_runs/number-model-trial-v1/2020041.json').unlink()
        self.assertEqual(self.freeze()['status'],'waiting_for_models')
        self.assertFalse(directory(self.data).exists())

    def test_waiting_for_lock_does_not_extend_the_current_issue_deadline(self):
        times=iter([self.now,self.now.replace(hour=13)])
        self.assertEqual(publish(self.data,clock=lambda:next(times))['status'],'missed_cutoff')
        self.assertFalse((directory(self.data)/'protocol.json').exists())

    def test_unsigned_protocol_cannot_be_signed_after_its_original_deadline(self):
        self.freeze();root=directory(self.data)
        (root/'2020041.json').unlink();(root/'2020041.json.tsr').unlink()
        protocol=root/'protocol.json';e=read_checked(protocol)
        e['payload']['operational_cutoff']=(self.initial_time-timedelta(seconds=1)).isoformat()
        e['sha256']=digest(e['payload']);protocol.write_text(json.dumps(e));protocol.with_suffix('.json.tsr').unlink()
        with patch('scripts.freeze_ticket_trial.publication_stamp') as stamp:
            with self.assertRaisesRegex(ValueError,'截止后禁止补签'):self.freeze()
        stamp.assert_not_called();self.assertFalse(protocol.with_suffix('.json.tsr').exists())

    def test_operations_retains_failure_and_does_not_interrupt_existing_research(self):
        with patch('src.pool11_trial.publish',side_effect=ValueError('source conflict')):
            result=pool11_trial_tick(self.data,{'status':'already_frozen'})
        self.assertEqual(result['status'],'failed')
        self.assertEqual(json.loads((self.data/'pool11-trial-status.json').read_text())['error'],'source conflict')
        self.assertEqual(pool11_trial_tick(self.data,{'status':'failed'})['status'],'waiting_for_models')

    def test_readonly_http_files_bounds_and_tamper_error(self):
        from src.web.review_api import router
        self.freeze();app=FastAPI();app.include_router(router)
        with patch('src.web.review_api.DATA_ROOT',self.data),TestClient(app) as client:
            report=client.get('/api/recommendations/pool11-trial').json()
            self.assertEqual(len(report['periods'][0]['rows']),6)
            self.assertEqual(client.get(report['periods'][0]['raw_file']).status_code,200)
            self.assertEqual(client.get(report['protocol_file']+'.tsr').status_code,200)
            self.assertEqual(client.get('/api/recommendations/pool11-trial?limit=0').status_code,422)
            self.assertEqual(client.get('/api/recommendations/pool11-trial/files/auth.json').status_code,404)
            path=directory(self.data)/'2020041.json';e=read_checked(path);e['payload']['issue']='2020042'
            path.write_text(json.dumps(e))
            self.assertEqual(client.get('/api/recommendations/pool11-trial').status_code,409)


if __name__=='__main__':unittest.main()
