import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from src.efficiency import partition_cover
from src.fetcher import DrawRecord, save_to_csv
from src.prospective_review import MODELS, prospective_review
from src.recommendations import archive_interactive, daily_freeze
from src.research.audit import read_checked, write_new
from src.research.timestamp import publication_evidence
from scripts.freeze_ticket_trial import build_plans
from scripts.freeze_number_trial import publish
from test_research import sample_history, small_config


class ProspectiveReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name); self.records = sample_history(40)
        self.now = datetime(2020, 2, 10, 2, tzinfo=timezone.utc)
        self.token = {'signed_at': '2020-02-10T02:00:01+00:00'}
        self.stamps = patch('src.research.timestamp.verify_timestamp', return_value=self.token)
        self.stamps.start(); self.addCleanup(self.stamps.stop)
        self.manifest_stamp = patch('src.prospective_review.verify_timestamp', return_value=self.token)
        self.manifest_stamp.start(); self.addCleanup(self.manifest_stamp.stop)
        save_to_csv(self.records, self.data / 'kl8_history.csv')
        daily_freeze(self.data, self.records, {'research': small_config(top_k=30, pick_n=10, tickets=5).to_dict(),
            'efficiency_version': 4}, clock=lambda: self.now)
        self.parent_path = self.data / 'recommendations/daily/2020041.json'
        self.parent = read_checked(self.parent_path)

    def models(self):
        parent = self.parent['payload']; issue = parent['issue']
        models = {n: {'ranking': list(range(1, 81))[i:] + list(range(1, 81))[:i]}
                  for i, n in enumerate(MODELS)}
        self.forecast = {'issue': issue, 'data_cutoff': parent['data_cutoff'],
                         'training_cutoff': parent['data_cutoff'], 'models': models}
        p = {'kind': 'prospective_research_forecasts', 'forecast': self.forecast,
            'research_only': True, 'known_outcome_at_generation': False,
            'published_at': self.now.isoformat(), 'operational_cutoff': parent['operational_cutoff'],
            'input_history_sha256': parent['input_history_sha256'], 'parent_daily_sha256': self.parent['sha256'],
            'tickets': {n: {str(k): partition_cover(m['ranking'][:k]) for k in (20, 30, 40)} for n, m in models.items()}}
        path = self.data / f'research_runs/number-model-trial-v1/{issue}.json'
        write_new(path, p)
        return path, p

    def allocations(self):
        payload = self.parent['payload']; plans = build_plans(payload, self.parent['sha256'], 'source', 'a'*64)
        archives = []
        for plan in plans:
            a = archive_interactive(self.data, plan, self.records, clock=lambda: self.now)
            path = self.data / f'recommendations/interactive/2020041/{a["archive_id"]}.json'
            archives.append({**a, 'sha256': read_checked(path)['sha256']})
        path = self.data / 'research_runs/ticket-objective-trial-v1/2020041.json'
        write_new(path, {'issue': '2020041', 'research_only': True, 'parent_daily_sha256': self.parent['sha256'],
                         'operational_cutoff': payload['operational_cutoff'], 'archives': archives})
        return archives

    def settled(self):
        draw = DrawRecord('2020041', self.now.date(), frozenset(range(1, 21)))
        save_to_csv([*self.records, draw], self.data / 'kl8_history.csv')

    def test_missing_trials_are_not_reconstructed_from_daily_forecasts(self):
        r = prospective_review(self.data)
        self.assertFalse(r['available']); self.assertEqual(r['periods'], [])
        self.assertEqual(r['summaries'], [])

    def test_api_calibration_preserves_original_report_sources_and_rejects_invalid_scores(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.web.review_api import router
        path, payload = self.models()
        for model in payload['forecast']['models'].values():
            model['probabilities'] = [.25]*80
        path.unlink(); write_new(path, payload); self.settled()
        original = prospective_review(self.data)
        before = {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        app = FastAPI(); app.include_router(router)
        with patch('src.web.review_api.DATA_ROOT', self.data), TestClient(app) as client:
            response = client.get('/api/recommendations/prospective-review')
            self.assertEqual(response.status_code, 200)
            report = response.json()
            self.assertEqual(report['content_sha256'], original['content_sha256'])
            self.assertEqual(report['calibration']['prospective_content_sha256'], original['content_sha256'])
            self.assertEqual(report['calibration']['common_periods'], 1)
            self.assertEqual(report['review_window']['requested_limit'], 30)
            self.assertEqual(report['review_window']['common_scored_periods'], 1)
            expanded = client.get('/api/recommendations/prospective-review?limit=120').json()
            self.assertEqual(expanded['review_window']['requested_limit'], 120)
            self.assertEqual(expanded['review_window']['publication_periods'], 1)
            self.assertEqual(expanded['content_sha256'], report['content_sha256'])
            self.assertEqual(expanded['calibration'], report['calibration'])
            compact = client.get('/api/recommendations/prospective-review?limit=120&compact=true&detail_issue=2020041').json()
            self.assertEqual(compact['content_sha256'], expanded['content_sha256'])
            self.assertEqual(compact['calibration'], expanded['calibration'])
            self.assertEqual(compact['review_window'], expanded['review_window'])
            self.assertEqual(compact['coverage_audit'], expanded['coverage_audit'])
            self.assertEqual(expanded['coverage_audit']['prospective_content_sha256'], original['content_sha256'])
            self.assertFalse(expanded['coverage_audit']['promotion_allowed'])
            self.assertEqual(compact['periods'][0]['rows'], expanded['periods'][0]['rows'])
            self.assertEqual(compact['delivery']['selected_issue'], '2020041')
            self.assertNotIn('delivery', expanded)
            self.assertEqual(client.get('/api/recommendations/prospective-review?compact=true&detail_issue=x').status_code, 422)
            for model in report['calibration']['summaries']:
                self.assertEqual(model['mean_brier'], .1875)
                self.assertEqual(model['periods'], 1)
                self.assertEqual(client.get(model['trace'][0]['raw_file']).status_code, 200)
            self.assertEqual(before, {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()})
            payload['forecast']['models']['marginal_eb']['probabilities'][0] = .3
            path.unlink(); write_new(path, payload)
            self.assertEqual(client.get('/api/recommendations/prospective-review').status_code, 409)
            self.assertEqual(client.get('/api/recommendations/prospective-review?compact=true').status_code, 409)

    def test_automation_check_time_does_not_change_trial_content_hash_or_block_review(self):
        self.models()
        first = prospective_review(self.data)
        status = self.data/'research-trials-status.json'
        status.write_text(json.dumps({'status': 'already_frozen', 'checked': 'later'}))
        second = prospective_review(self.data)
        self.assertEqual(first['content_sha256'], second['content_sha256'])
        self.assertEqual(second['automation']['status'], 'already_frozen')
        status.write_text('invalid json')
        third = prospective_review(self.data)
        self.assertEqual(first['periods'], third['periods'])
        self.assertEqual(third['automation']['status'], 'unavailable')

    def test_pending_trials_preserve_actual_numbers_without_zero_hits_or_prizes(self):
        self.models(); self.allocations()
        r = prospective_review(self.data)
        self.assertEqual(len(r['periods'][0]['rows']), 18)
        self.assertEqual(r['summaries'], [])
        self.assertEqual(r['comparisons'], [])
        self.assertEqual(r['replacement_summaries'], [])
        self.assertTrue(r['periods'][0]['replacements'])
        self.assertTrue(all(x['hit_delta'] is None for x in r['periods'][0]['replacements']))
        for row in r['periods'][0]['rows']:
            self.assertEqual(row['status'], 'pending')
            self.assertTrue(row['timing_eligible']); self.assertFalse(row['eligible'])
            self.assertIsNone(row['summary']['covered_winner_count'])
            self.assertIsNone(row['summary']['total_prize'])
            self.assertTrue(all(n['draw_hit'] is None for n in row['ranked_numbers']))

    def test_archived_equal_scores_are_explained_without_changing_tickets_or_scores(self):
        path,p=self.models()
        for model in p['forecast']['models'].values():model['probabilities']=[.25]*80
        path.unlink();write_new(path,p);raw=path.read_bytes()
        report=prospective_review(self.data)
        row=next(r for r in report['periods'][0]['rows'] if r['key']=='number:marginal_eb:20')
        self.assertTrue(row['score_evidence']['flat']);self.assertEqual(row['score_evidence']['boundary']['score_tie_count'],80)
        self.assertIn('同分破局',row['ranked_numbers'][0]['reason'])
        self.assertEqual(row['ranked_numbers'][0]['score_estimate'],.25)
        self.assertEqual(path.read_bytes(),raw);self.assertEqual(report['stability'],[])

    def test_stability_excludes_pending_and_unsigned_trials(self):
        path,_=self.models();self.settled()
        report=prospective_review(self.data)
        self.assertTrue(all(s['periods']==1 for s in report['stability']))
        with patch('src.research.timestamp.verify_timestamp',side_effect=lambda p,*args:None if p==path else self.token):
            excluded=prospective_review(self.data)
        self.assertFalse(any(s['key'].startswith('number:') for s in excluded['stability']))

    def test_settled_readonly_review_has_complete_exposures_and_common_period_pairs(self):
        self.models(); self.allocations(); self.settled()
        before = {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        r = prospective_review(self.data)
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()})
        rows = {row['key']: row for row in r['periods'][0]['rows']}
        model = rows['number:marginal_eb:20']
        self.assertEqual(model['summary']['covered_winner_count'], 20)
        self.assertEqual(model['summary']['repeated_number_positions'], 0)
        self.assertEqual(sum(n['draw_hit'] for n in model['ranked_numbers']), 20)
        self.assertEqual(sum(n['exposure'] for n in model['ranked_numbers']), 20)
        self.assertEqual(model['pool']['numbers'], list(range(1, 21)))
        self.assertNotEqual(model['pool']['id'], rows['number:marginal_eb:30']['pool']['id'])
        pair = next(p for p in r['comparisons'] if p['key'] == 'number:marginal_eb:20' and p['reference'] == 'model')
        self.assertEqual(pair['periods'], 1)
        self.assertEqual(pair['mean_hit_delta'], 20 - rows['model:20']['summary']['covered_winner_count'])
        self.assertIsNone(pair['complete_net_delta'])
        self.assertEqual(pair['prize_complete_pairs'], 0)
        exchange = next(x for x in r['periods'][0]['replacements'] if x['key'] == 'number:marginal_eb:20')
        self.assertEqual(exchange['hit_delta'], pair['mean_hit_delta'])
        self.assertEqual(len(exchange['rescued_winners'])-len(exchange['lost_winners']),exchange['hit_delta'])
        aggregate = next(x for x in r['replacement_summaries'] if x['key'] == 'number:marginal_eb:20')
        self.assertEqual(aggregate['total_hit_delta'],exchange['hit_delta'])
        self.assertIsNone(next(s for s in r['summaries'] if s['key']=='number:marginal_eb:20')['total_prize'])
        self.assertFalse(r['default_replacement_allowed']); self.assertIsNone(r['inference'])

    def test_late_or_missing_model_attestation_excludes_it_without_scoring_zero(self):
        path, _ = self.models(); self.settled()
        for token in (None, {'signed_at': '2020-02-10T13:00:00+00:00'}):
            def stamps(p, *args):
                return token if p == path else self.token
            with patch('src.research.timestamp.verify_timestamp', side_effect=stamps):
                r = prospective_review(self.data)
            self.assertTrue(all(row['status'] == 'excluded' for row in r['periods'][0]['rows'] if row['family'] == 'number_model'))
            self.assertFalse(any(s['key'].startswith('number:') for s in r['summaries']))
            self.assertEqual(r['comparisons'], [])

    def test_known_outcome_and_changed_input_prefix_cannot_enter_aggregates(self):
        path, p = self.models(); self.settled()
        p['known_outcome_at_generation'] = True
        path.unlink(); write_new(path, p)
        r = prospective_review(self.data)
        self.assertFalse(any(s['key'].startswith('number:') for s in r['summaries']))
        path.unlink(); p['known_outcome_at_generation'] = False; write_new(path, p)
        changed = list(self.records)
        changed[0] = DrawRecord(changed[0].issue, changed[0].draw_date, frozenset(range(1, 21)))
        save_to_csv([*changed, DrawRecord('2020041', self.now.date(), frozenset(range(1, 21)))], self.data/'kl8_history.csv')
        r = prospective_review(self.data)
        self.assertEqual(r['summaries'], [])

    def test_conflicting_second_model_publication_is_not_selected_by_its_result(self):
        path, p = self.models()
        duplicate = self.data/'research_runs/review-other/models41-prospective-trial.json'
        write_new(duplicate, p)
        self.assertEqual(len(prospective_review(self.data)['periods']), 1)
        duplicate.unlink(); p['published_at'] = '2020-02-10T02:00:02+00:00'; write_new(duplicate, p)
        with self.assertRaises(ValueError): prospective_review(self.data)

    def test_parent_identity_complete_rankings_and_actual_ticket_union_are_checked(self):
        path, original = self.models()
        for change in ('parent', 'ranking', 'tickets', 'cutoff'):
            p = json.loads(json.dumps(original))
            if change == 'parent': p['parent_daily_sha256'] = 'b'*64
            if change == 'ranking': p['forecast']['models']['marginal_eb']['ranking'][0] = 2
            if change == 'tickets': p['tickets']['marginal_eb']['20'][0][0] = 80
            if change == 'cutoff': p['forecast']['training_cutoff'] = '2020042'
            path.unlink(); write_new(path, p)
            with self.assertRaises(ValueError): prospective_review(self.data)

    def test_future_publisher_matches_studied_sources_and_refuses_after_cutoff(self):
        _, p = self.models()
        # Remove fixture prediction: the publisher must create a new future archive.
        path = self.data/'research_runs/number-model-trial-v1/2020041.json'; path.unlink()
        source = {n: hashlib.sha256(Path(n).read_bytes()).hexdigest()
                  for n in ('src/number_predictor.py', 'src/research/number_accuracy.py')}
        study = self.data/'study.json'; write_new(study, {'source': source})
        with patch('scripts.freeze_number_trial.verify_timestamp', return_value=self.token), \
             patch('scripts.freeze_number_trial.number_candidates_next', return_value=self.forecast), \
             patch('scripts.freeze_number_trial.publication_stamp', return_value=(self.token, None)):
            preview = publish(self.data, study, clock=lambda: self.now, dry_run=True)
            self.assertEqual(preview['status'], 'preview'); self.assertFalse(path.exists())
            self.assertEqual(preview['payload']['tickets'], p['tickets'])
            with self.assertRaises(ValueError):
                publish(self.data, study, clock=lambda: datetime(2020, 2, 10, 13, tzinfo=timezone.utc))
            self.assertFalse(path.exists())

    def test_publication_evidence_uses_retained_supplement_without_writing(self):
        path = self.parent_path; original = path.read_bytes()
        supplemental = path.with_suffix('.json.publication-order.tsr'); supplemental.write_bytes(b'existing token')
        first = {'signed_at': '2020-02-10T02:00:00+00:00'}
        later = {'signed_at': '2020-02-10T02:00:02+00:00'}
        with patch('src.research.timestamp.verify_timestamp', side_effect=lambda p, response=None: later if response else first):
            proof = publication_evidence(path, '2020-02-10T02:00:00.500000+00:00', '2020-02-10T12:00:00+00:00')
        self.assertEqual(proof['timestamp'], later); self.assertTrue(proof['publication_order_verified'])
        self.assertEqual(proof['timestamp_response'], supplemental.name)
        self.assertEqual(path.read_bytes(), original); self.assertEqual(supplemental.read_bytes(), b'existing token')
        supplemental.unlink()
        with patch('src.research.timestamp.verify_timestamp', return_value=first):
            proof = publication_evidence(path, '2020-02-10T02:00:00.500000+00:00', '2020-02-10T12:00:00+00:00')
        self.assertFalse(proof['publication_order_verified'])

    def test_future_model_publish_is_immutable_and_idempotent(self):
        path, _ = self.models(); path.unlink()
        study = self.data/'study.json'
        write_new(study, {'source': {n: hashlib.sha256(Path(n).read_bytes()).hexdigest()
            for n in ('src/number_predictor.py', 'src/research/number_accuracy.py')}})
        def stamp(file, *args):
            file.with_suffix('.json.tsr').write_bytes(b'fixture token')
            return self.token, None
        with patch('scripts.freeze_number_trial.verify_timestamp', return_value=self.token), \
             patch('scripts.freeze_number_trial.number_candidates_next', return_value=self.forecast), \
             patch('scripts.freeze_number_trial.publication_stamp', side_effect=stamp):
            first = publish(self.data, study, clock=lambda: self.now)
            raw = path.read_bytes()
            second = publish(self.data, study, clock=lambda: self.now)
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(second['status'], 'already_frozen'); self.assertEqual(path.read_bytes(), raw)

    def test_repeating_allocation_publication_after_a_release_cannot_add_duplicate_trials(self):
        from scripts.freeze_ticket_trial import publish as publish_allocations
        def stamp(file, *args):
            token = file.with_suffix('.json.tsr')
            if not token.exists(): token.write_bytes(b'fixture token')
            return self.token
        def publication(file, *args):
            return stamp(file), None
        with patch('scripts.freeze_ticket_trial.verify_timestamp', return_value=self.token), \
             patch('scripts.freeze_ticket_trial.stamp_file', side_effect=stamp), \
             patch('scripts.freeze_ticket_trial.publication_stamp', side_effect=publication):
            first = publish_allocations(self.data, 'frozen allocator', 'a'*64, clock=lambda: self.now)
            before = {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
            with patch('src.recommendations.source_snapshot', return_value={'new-release': 'b'*64}):
                second = publish_allocations(self.data, 'frozen allocator', 'a'*64, clock=lambda: self.now)
        self.assertEqual(first, second)
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()})


if __name__ == '__main__': unittest.main()
