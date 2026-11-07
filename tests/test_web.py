import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.fetcher import save_to_csv
from src.web.app import app
from src.play_store import load_play
from src.research.jobs import worker
from test_research import sample_history, small_config


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.draws = root / 'draws.csv'
        save_to_csv(sample_history(50), self.draws)
        config = root / 'config.json'
        config.write_text('{"master_seed":886688}')
        for target, value in [('src.web.api.DEFAULT_DATA_PATH', self.draws),
                              ('src.web.api.DEFAULT_PLAY_STORE', root / 'plays.json'),
                              ('src.web.api.DEFAULT_CONFIG_PATH', config),
                              ('src.web.research_api.DEFAULT_DATA_PATH', self.draws),
                              ('src.web.research_api.ARTIFACT_ROOT', root / 'runs')]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.store = root / 'plays.json'
        self.runs = root / 'runs'
        self.client = TestClient(app, raise_server_exceptions=False)

    def records(self):
        return [r.to_dict() for r in load_play(self.store)]

    def test_save_settle_and_duplicate_identity(self):
        response = self.client.post('/api/plans/generate', json={'pick_n': 10, 'bets': 8, 'issue': '2020001'})
        self.assertEqual(response.status_code, 200)
        plan = response.json()['plan']
        self.assertEqual(plan['cost'], 16)
        first = self.client.post('/api/records', json=plan)
        second = self.client.post('/api/records', json=plan)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()['id'], second.json()['id'])
        self.assertEqual(len(self.records()), 1)
        self.assertEqual(self.client.post('/api/records/settle').status_code, 200)

    def test_server_recomputes_cost_and_rejects_invalid_numbers(self):
        plan = self.client.post('/api/plans/generate', json={'pick_n': 4, 'bets': 2}).json()['plan']
        plan['cost'] = 0.1
        self.assertEqual(self.client.post('/api/records', json=plan).status_code, 200)
        self.assertEqual(self.records()[0]['cost'], 4)
        plan['tickets'][0] = [1, 1, 2, 3]
        self.assertEqual(self.client.post('/api/records', json=plan).status_code, 400)
        self.assertEqual(self.client.post('/api/plans/generate', json={
            'mode': 'compound', 'pool_size': 40}).status_code, 400)

    def test_research_job_number_evidence_and_invalid_config(self):
        result = self.client.post('/api/research/evaluate', json={'config': small_config().to_dict(), 'limit': 8})
        self.assertEqual(result.status_code, 202, result.text)
        run_id = result.json()['run_id']
        worker(self.runs, threading.Event(), exit_when_idle=True)
        report = json.loads((self.runs / run_id / 'report.json').read_text())
        self.assertEqual(report['periods'], 8)
        inspected = self.client.get(f"/api/research/runs/{run_id}/numbers/{report['first_issue']}")
        self.assertEqual(inspected.status_code, 200)
        self.assertEqual(len(inspected.json()['numbers']), 80)
        self.assertEqual(self.client.get('/api/research/runs/invalid/numbers/2020001').status_code, 422)
        self.assertEqual(self.client.post('/api/research/evaluate', json={
            'config': {'top_k': 1}, 'limit': 8}).status_code, 400)

    def test_compute_app_exposes_no_auth_pages_or_read_routes(self):
        for path in ('/api/auth/session', '/api/overview', '/api/records', '/api/draws', '/research',
                     '/static/index.html', '/healthz', '/docs', '/openapi.json', '/api/research/jobs'):
            self.assertIn(self.client.get(path).status_code, {404, 405}, path)

    def test_per_issue_mode_changes_numbers_and_validates_mode(self):
        for payload in ({'mode': 'single_multi', 'pick_n': 10, 'bets': 3},
                        {'mode': 'compound', 'pick_n': 10, 'pool_size': 11},
                        {'mode': 'dantuo', 'pick_n': 5, 'bankers': 2, 'drags': 6}):
            payload = {**payload, 'number_mode': 'per_issue'}
            first = self.client.post('/api/plans/generate', json={**payload, 'issue': '2020051'}).json()['plan']
            second = self.client.post('/api/plans/generate', json={**payload, 'issue': '2020052'}).json()['plan']
            self.assertNotEqual(first['tickets'], second['tickets'], payload['mode'])
            self.assertEqual(self.client.post('/api/plans/generate', json={
                **payload, 'number_mode': 'invalid'}).status_code, 400)

    def test_retired_optimized_records_cannot_be_saved(self):
        plan = self.client.post('/api/plans/generate', json={'pick_n': 10, 'bets': 2}).json()['plan']
        self.assertEqual(self.client.post('/api/records', json={**plan, 'mode': 'optimized'}).status_code, 400)
        self.assertEqual(self.records(), [])

if __name__ == '__main__':
    unittest.main()
