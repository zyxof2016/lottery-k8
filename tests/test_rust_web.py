"""End-to-end checks against the actual Rust listener and compatibility worker."""
import gzip
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

import requests
from dataclasses import asdict
from src.fetcher import load_from_csv, save_to_csv
from src.play_store import load_play, summarize_play
from src.research.pipeline import number_evidence
from test_research import sample_history, small_config

ROOT = Path(__file__).resolve().parents[1]
BINARY = max((p for p in (ROOT/'lottery-server', ROOT/'target/release/lottery-server') if p.exists()),
             key=lambda p: p.stat().st_mtime, default=ROOT/'target/release/lottery-server')


@unittest.skipUnless(BINARY.exists(), 'build the Rust server first')
class RustWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'src').symlink_to(ROOT/'src', target_is_directory=True)
        (self.root/'Cargo.lock').symlink_to(ROOT/'Cargo.lock')
        (self.root/'data').mkdir()
        save_to_csv(sample_history(80),self.root/'data/kl8_history.csv')
        (self.root/'data/config.json').write_text('{"master_seed":886688}')
        self.env = {**os.environ,'LOTTERY_REQUIRE_HTTPS':'0','LOTTERY_TRUST_PROXY':'0',
                    'LOTTERY_PYTHON':sys.executable,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
        self.env['LOTTERY_BIND']=f'127.0.0.1:{port}'
        self.log = (self.root/'server.log').open('w+')
        self.addCleanup(self.log.close)
        self.process = subprocess.Popen([str(BINARY)],cwd=self.root,env=self.env,stdout=self.log,stderr=self.log)
        self.addCleanup(self.stop)
        self.url=f'http://127.0.0.1:{port}'
        self.client=requests.Session()
        self.addCleanup(self.client.close)
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            if self.process.poll() is not None:
                self.fail('Rust exited during startup: '+(self.root/'server.log').read_text())
            try:
                if requests.get(self.url+'/healthz',timeout=1).status_code==200:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(.05)
        else:
            self.fail('Rust startup failed: '+(self.root/'server.log').read_text())

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill();self.process.wait()

    def get(self,path):
        response=self.client.get(self.url+path,timeout=20)
        self.assertEqual(response.status_code,200,response.text[:1000])
        return response.json()

    def post(self,path,body):
        response=self.client.post(self.url+path,json=body,timeout=30)
        self.assertLess(response.status_code,300,response.text[:1000])
        return response.json()

    def test_compound11_real_http_storage_and_archive(self):
        plan=self.post('/api/plans/generate',{'mode':'compound','pool_size':11,'pick_n':10,'issue':'2020001'})['plan']
        self.assertEqual(plan['cost'],22);self.assertEqual(len(plan['compound_numbers']),11)
        saved=self.post('/api/records',plan)
        record=next(r for r in self.get('/api/records') if r['id']==saved['id'])
        self.assertEqual(record['compound_numbers'],plan['compound_numbers'])
        archive=plan['recommendation_archive']['archive_id']
        raw=self.get(f'/api/recommendations/files/interactive/2020001/{archive}.json')
        self.assertEqual(raw['payload']['plan']['compound_numbers'],plan['compound_numbers'])
        review=self.get('/api/recommendations/issues/2020001?archive=interactive:'+archive)
        self.assertEqual(review['detail']['summary']['bets'],11)
        self.assertEqual(review['detail']['summary']['duplicate_tickets'],0)
        self.assertEqual(review['detail']['summary']['coverage_count'],11)
        retired=self.client.post(self.url+'/api/plans/generate',json={'mode':'optimized','plan_type':'jackpot_balanced_11'},timeout=30)
        self.assertEqual(retired.status_code,400)

    def test_service_has_no_login_routes_or_credentials(self):
        for name in ('auth.json','auth.sqlite3','admin-password.txt'):
            self.assertFalse((self.root/'data'/name).exists(),name)
        for method, path in (('GET','/api/auth/session'),('POST','/api/auth/login'),('POST','/api/auth/logout'),('GET','/static/auth.js')):
            self.assertEqual(self.client.request(method,self.url+path).status_code,404,path)
        self.assertFalse(self.client.cookies)

    def test_anonymous_writes_are_rate_limited(self):
        for _ in range(60):
            self.assertEqual(self.client.post(self.url+'/api/config',json={}).status_code,422)
        response=self.client.post(self.url+'/api/config',json={'master_seed':4})
        self.assertEqual(response.status_code,429)
        self.assertEqual(self.get('/api/config'),{'master_seed':886688})

    def test_complete_compound_diagnostics_survive_real_http_save_archive_and_backtest(self):
        for n, m, bets in ((9, 10, 10), (10, 11, 11)):
            plan = self.post('/api/plans/generate', {'mode': 'compound', 'pick_n': n,
                'pool_size': m, 'issue': '2020001', 'number_mode': 'per_issue'})['plan']
            self.assertEqual((plan['bet_count'], plan['cost']), (bets, bets*2))
            self.assertEqual(plan['probabilities']['any_prize']['method'], 'exact_complete_compound_hypergeometric')
            saved = self.post('/api/records', plan)
            record = next(r for r in self.get('/api/records') if r['id'] == saved['id'])
            self.assertEqual(record['compound_numbers'], plan['compound_numbers'])
            archive = plan['recommendation_archive']['archive_id']
            raw = self.get(f'/api/recommendations/files/interactive/2020001/{archive}.json')
            self.assertEqual(raw['payload']['plan']['compound_analysis'], plan['compound_analysis'])
            detail = self.get('/api/recommendations/issues/2020001?archive=interactive:'+archive)['detail']
            self.assertEqual(detail['summary']['bets'], bets)
            report = self.post('/api/backtest/custom', {'mode': 'compound', 'pick_n': n,
                'pool_size': m, 'number_mode': 'per_issue'})['report']
            self.assertEqual(report['compound_review']['full']['periods'], 80)

    def test_minimum_pool_real_http_uses_prior_calibration_and_preserves_unknown_outcomes(self):
        (self.root/'data/recommendations.json').write_text(json.dumps({'research': small_config(weight_window=40).to_dict()}))
        overview = self.get('/api/recommendations/rank-coverage')
        pending = overview['issues'][0]['issue']
        view = self.get('/api/recommendations/rank-coverage/'+pending+'?minimum_target=18&minimum_coverage=.5')
        self.assertEqual(view['status'], 'pending')
        from src.rank_coverage import ALGORITHMS
        self.assertEqual(len(view['algorithms']), len(ALGORITHMS))
        self.assertEqual(view['minimum_pool_settings'], {'target': 18, 'reference_coverage': .5, 'pool_limit': 20})
        for row in view['algorithms']:
            candidate = row['minimum_pool']
            self.assertFalse(candidate['is_frozen'])
            self.assertIsNone(candidate['candidate']['hits'])
            self.assertLessEqual(candidate['candidate']['size'], 20)
            self.assertEqual(candidate['candidate']['numbers'],
                             candidate['candidate_ranking'][:candidate['candidate']['size']])
            self.assertLess(candidate['candidate']['calibration_cutoff'], pending)
        settled = self.get('/api/recommendations/rank-coverage/2020080?minimum_target=18&minimum_coverage=.5')
        self.assertEqual(settled['status'], 'settled')
        for row in settled['algorithms']:
            pool = row['minimum_pool']['candidate']
            self.assertEqual(pool['hits'], len(set(pool['numbers']) & set(settled['draw_numbers'])))
        self.assertEqual(self.get('/api/records'), [])

    def test_prize_pool_real_http_keeps_complete_bets_and_reproducible_saved_evidence(self):
        from math import comb
        save_to_csv(sample_history(140), self.root/'data/kl8_history.csv')
        for n, m in ((9, 10), (10, 10), (10, 11)):
            plan = self.post('/api/plans/generate', {'pick_n': n,
                'mode': 'single_multi' if n == m else 'compound', 'bets': 1, 'pool_size': m,
                'issue': '2020141', 'number_mode': 'per_issue', 'selection_method': 'prize_pool_v1'})['plan']
            self.assertEqual((plan['bet_count'], plan['cost']), (comb(m, n), 2*comb(m, n)))
            self.assertFalse(plan['pool_metadata']['fallback'])
            saved = self.post('/api/records', plan)
            stored = next(r for r in self.get('/api/records') if r['id'] == saved['id'])
            self.assertEqual(stored['pool_metadata'], plan['pool_metadata'])
            archived = self.get('/api/recommendations/files/interactive/2020141/'
                + plan['recommendation_archive']['archive_id'] + '.json')['payload']
            self.assertEqual(archived['plan']['pool_metadata'], plan['pool_metadata'])
            self.assertLess(archived['data_cutoff'], plan['issue'])

    def test_native_reads_and_anonymous_bridge_writes(self):
        self.assertEqual(self.client.post(self.url+'/api/config',json={},headers={'Origin':'https://evil.invalid'}).status_code,403)
        self.assertEqual(self.client.post(self.url+'/api/config',data=b'x'*1048577).status_code,413)
        first=self.post('/api/plans/generate',{'pick_n':10,'bets':8,'issue':'2020001'})['plan']
        second=self.post('/api/plans/generate',{'pick_n':10,'bets':8,'issue':'2020001'})['plan']
        self.assertEqual(first['tickets'],second['tickets'])
        saved=self.post('/api/records',first)
        self.assertEqual(self.post('/api/records',first)['id'],saved['id'])
        self.post('/api/records/settle',{})
        pending=self.post('/api/plans/generate',{'pick_n':4,'issue':'2030001','bets':2})['plan']
        pending_id=self.post('/api/records',pending)['id']
        plays=load_play(self.root/'data/play_predictions.json')
        self.assertEqual(sorted(r['id'] for r in self.get('/api/records')),sorted(r.id for r in plays))
        self.assertEqual([r['issue'] for r in self.get('/api/records?status=pending')],['2030001'])
        expected={k:v for k,v in asdict(summarize_play(plays)).items()}
        summary=self.get('/api/summary')
        for key,value in expected.items():
            self.assertAlmostEqual(summary[key],value,msg=key) if isinstance(value,float) else self.assertEqual(summary[key],value,key)
        overview=self.get('/api/overview')
        self.assertEqual(overview['summary']['pending_cost'],4)
        self.assertEqual(overview['summary']['net_profit'],expected['total_fixed_prize']-expected['settled_cost'])
        self.assertEqual(overview['master_seed'],886688)
        draws=load_from_csv(self.root/'data/kl8_history.csv')
        self.assertEqual(overview['latest_draw']['issue'],draws[-1].issue)
        self.assertEqual(self.get('/api/draws?limit=3'),[{'issue':r.issue,'date':r.draw_date.isoformat(),'numbers':r.sorted_numbers()} for r in reversed(draws[-3:])])
        self.assertEqual(self.get('/api/config'),{'master_seed':886688})
        self.assertEqual(self.post('/api/config',{'master_seed':4})['master_seed'],4)
        self.assertEqual(self.get('/api/config'),{'master_seed':4})
        self.assertTrue(self.client.delete(self.url+'/api/records/'+pending_id).json()['success'])
        self.assertEqual(self.get('/api/records?status=pending'),[])
        self.assertEqual(self.client.get(self.url+'/static/%2e%2e/bridge.py').status_code,404)
        for path in ('/docs','/openapi.json','/redoc'):
            self.assertEqual(self.client.get(self.url+path).status_code,404,path)

    def test_background_queue_indexed_funnel_and_streaming_artifacts(self):
        job=self.post('/api/research/jobs',{'config':small_config().to_dict(),'limit':8})
        for _ in range(200):
            status=self.get('/api/research/jobs/'+job['run_id'])
            if status['status'] in ('completed','failed','interrupted'):
                break
            time.sleep(.1)
        self.assertEqual(status['status'],'completed',status)
        report=self.get(status['report_url']); self.assertEqual(report['periods'],8)
        data=self.get(f"/api/research/runs/{job['run_id']}/numbers/{report['first_issue']}")
        index=self.root/f"data/research_runs/{job['run_id']}/trace-index.sqlite3"
        with sqlite3.connect(index) as db:
            row=json.loads(gzip.decompress(db.execute('SELECT payload FROM trace WHERE issue=?',(report['first_issue'],)).fetchone()[0]))
        reference=number_evidence(row['forecast'],'fusion_adaptive',row['outcome']['draw_numbers'])
        for actual, expected in zip(data['numbers'],reference):
            for key in expected:
                self.assertEqual(actual[key],expected[key],f"number={expected['number']} field={key}")
        trace=self.client.get(self.url+status['trace_url'],timeout=20)
        self.assertEqual(len(gzip.decompress(trace.content).splitlines()),8)
        plain=self.client.get(self.url+status['trace_url'].removesuffix('.gz'),timeout=20)
        self.assertEqual(plain.content,gzip.decompress(trace.content))
        self.assertEqual(self.client.get(self.url+'/api/research/runs/invalid/report.json').status_code,422)
        self.assertEqual(self.client.get(self.url+status['report_url'].replace('report.json','private.txt')).status_code,404)

    def test_prospective_review_reads_actual_trials_and_checks_download_identity(self):
        from datetime import datetime, timedelta, timezone
        from src.efficiency import partition_cover
        from src.recommendations import daily_freeze
        from src.research.audit import read_checked, write_new
        records = sample_history(80)
        date = records[-1].draw_date + timedelta(days=1)
        clock = lambda: datetime.combine(date, datetime.min.time(), timezone.utc)
        daily_freeze(self.root/'data', records, {'research': small_config(top_k=30, pick_n=10, tickets=5).to_dict(),
            'efficiency_version': 4}, clock=clock)
        issue = f'{int(records[-1].issue)+1:07d}'
        parent = read_checked(self.root/f'data/recommendations/daily/{issue}.json')
        order = list(range(1, 81))
        models = {n: {'ranking': order} for n in ('marginal_eb','pooled_logistic','transition_ridge')}
        payload = {'kind': 'prospective_research_forecasts', 'research_only': True,
            'published_at': clock().isoformat(), 'operational_cutoff': parent['payload']['operational_cutoff'],
            'known_outcome_at_generation': False, 'parent_daily_sha256': parent['sha256'],
            'input_history_sha256': parent['payload']['input_history_sha256'],
            'forecast': {'issue': issue, 'data_cutoff': records[-1].issue, 'models': models},
            'tickets': {n: {str(k): partition_cover(order[:k]) for k in (20,30,40)} for n in models}}
        path = self.root/f'data/research_runs/number-model-trial-v1/{issue}.json'
        envelope = write_new(path,payload)
        report = self.get('/api/recommendations/prospective-review')
        self.assertEqual(len(report['periods'][0]['rows']),15)
        self.assertEqual(report['summaries'],[])
        self.assertTrue(all(r['status']=='excluded' for r in report['periods'][0]['rows']))
        link='/api/recommendations/prospective-review/files/'+envelope['sha256']
        self.assertEqual(self.get(link),envelope)
        self.assertEqual(self.client.get(self.url+link+'.tsr').status_code,404)
        self.assertEqual(self.client.get(self.url+'/api/recommendations/prospective-review/files/not-a-digest').status_code,404)
        self.assertEqual(self.client.get(self.url+'/api/recommendations/prospective-review?limit=121').status_code,422)
        path.write_text('{"payload":{},"sha256":"wrong"}')
        self.assertEqual(self.client.get(self.url+'/api/recommendations/prospective-review').status_code,409)
        self.assertEqual(self.client.get(self.url+link).status_code,409)

    def test_actual_recommendation_archive_full_compound_review_and_download(self):
        for page in ('/reviews','/trials','/research','/pools'):
            response=self.client.get(self.url+page)
            self.assertEqual(response.status_code,200,page)
            self.assertIn('text/html',response.headers['content-type'])
        self.assertEqual(self.client.get(self.url+'/static/review_common.js').status_code,200)
        self.assertEqual(self.client.get(self.url+'/static/live_review.js').status_code,200)
        self.assertEqual(self.client.get(self.url+'/static/coverage_targets.js').status_code,200)
        self.assertEqual(self.get('/api/recommendations/coverage-targets')['maximum_size'],70)
        self.assertEqual(self.get('/api/recommendations/complementarity')['payload']['joint_comparisons'],30)
        coverage11 = self.get('/api/recommendations/pool11-coverage')
        self.assertEqual(coverage11['payload']['periods'],2007)
        self.assertFalse(coverage11['payload']['default_replacement_allowed'])
        self.assertEqual(self.get('/static/research/pool11-coverage-v1.json')['sha256'],coverage11['sha256'])
        ledger=self.get('/api/recommendations/live-review?limit=7')
        self.assertFalse(ledger['available']); self.assertEqual(ledger['missing_periods'],7)
        self.assertIsNone(ledger['compound11_monitor']['return_allocation']['break_even_rate'])
        from datetime import datetime, timedelta, timezone
        from src.fetcher import load_from_csv
        from src.recommendations import daily_freeze
        records=load_from_csv(self.root/'data/kl8_history.csv')
        now=datetime.combine(records[-1].draw_date+timedelta(days=1),datetime.min.time(),timezone.utc)
        daily_freeze(self.root/'data',records,{'research':small_config().to_dict()},clock=lambda:now)
        issue = f'{int(records[-1].issue) + 1:07d}'
        catalog = self.get('/api/recommendations/frozen-pools/' + issue)
        full = self.get('/api/recommendations/issues/' + issue + '?archive=daily')
        self.assertEqual(catalog['provenance']['sha256'], full['provenance']['sha256'])
        comparable = [{k: value for k, value in plan.items() if k in catalog['strategies'][0]}
                      for plan in full['strategies']]
        self.assertEqual(catalog['strategies'], comparable)
        self.assertTrue(self.get('/api/recommendations/frozen-pools/2020001')['missing'])
        followup=self.get('/api/recommendations/live-review?limit=7')['compound11_monitor']
        self.assertTrue(followup['rows'][0]['same_pool_same_budget'])
        self.assertEqual(followup['return_allocation']['pending_periods'],1)
        self.assertEqual(followup['paired']['periods'],0)
        self.assertEqual([g['multiple'] for g in followup['rows'][0]['return_allocation']['ticket_groups']],[8,1,1,1])
        self.assertEqual(self.client.get(self.url+'/api/recommendations/live-review?limit=121').status_code,422)
        self.assertEqual(self.client.get(self.url+'/static/vendor/vue-3.5.24.js').status_code,200)
        plan=self.post('/api/plans/generate',{'mode':'compound','pick_n':9,'pool_size':11,'issue':'2020001'})['plan']
        self.assertEqual(len(plan['tickets']),20)
        archive=plan['recommendation_archive']['archive_id']
        self.assertTrue(plan['recommendation_archive']['known_outcome_at_generation'])
        data=self.get('/api/recommendations/issues/2020001?archive=interactive:'+archive)
        self.assertEqual(data['detail']['summary']['bets'],55)
        self.assertEqual(data['detail']['summary']['total_number_positions'],495)
        self.assertEqual(len(data['detail']['numbers']),80)
        self.assertEqual(len(data['detail']['tickets']),55)
        self.assertFalse(data['provenance']['independent_timestamp_verified'])
        self.assertEqual(len(self.get('/api/records')),0)
        self.post('/api/records/settle',{})
        data=self.get('/api/recommendations/issues/2020001?archive=interactive:'+archive)
        self.assertTrue(data['provenance']['review_persisted'])
        raw=self.get(f'/api/recommendations/files/interactive/2020001/{archive}.json')
        self.assertEqual(len(raw['payload']['plan']['tickets']),55)
        self.assertEqual(self.client.get(self.url+'/api/recommendations/files/daily/private.json').status_code,404)
        self.assertEqual(self.client.get(self.url+'/api/recommendations/files/%2e%2e/auth.json').status_code,404)
        self.assertTrue(self.get('/api/recommendations/issues/2020002')['missing'])
        # A legacy result gets an additional correction; the original stays downloadable.
        from src.research.audit import digest
        original_path=self.root/f'data/recommendations/reviews/2020001/{archive}.json'
        original=json.loads(original_path.read_text());original['payload'].pop('settlement_version')
        original['sha256']=digest(original['payload']);original_path.write_text(json.dumps(original))
        original_bytes=original_path.read_bytes()
        self.post('/api/records/settle',{})
        corrected=self.get('/api/recommendations/issues/2020001?archive=interactive:'+archive)
        self.assertTrue(corrected['correction']['persisted'])
        artifact=corrected['correction']['file']
        result=self.get('/api/recommendations/files/'+artifact)
        self.assertEqual(result['payload']['supersedes_review_sha256'],original['sha256'])
        self.assertEqual(original_path.read_bytes(),original_bytes)
        self.assertEqual(self.client.get(self.url+f'/api/recommendations/files/corrections/2020001/{archive}-v2-bad.json').status_code,404)
