import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.fetcher import save_to_csv
from src.operations import research_trial_tick
from src.prospective_review import prospective_review
from src.recommendations import daily_freeze
from src.research.audit import read_checked, write_new
from src.trial_automation import SOURCES, trial_tick
from test_research import sample_history, small_config


class TrialAutomationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name); self.now = datetime(2020, 2, 10, 2, tzinfo=timezone.utc)
        save_to_csv(sample_history(40), self.data / 'kl8_history.csv')
        daily_freeze(self.data, sample_history(40), {'research': small_config(top_k=30, pick_n=10, tickets=5).to_dict(),
            'efficiency_version': 4}, clock=lambda: self.now)
        self.config = {'schema_version': 1, 'enabled': True,
            'source': {n: hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in SOURCES}}
        for name in ('number_study', 'allocation_study'):
            path = self.data / f'research_runs/{name}.json'
            parameters = read_checked(self.data/'recommendations/daily/2020041.json')['payload']['settings']['research']
            envelope = write_new(path, {'source': self.config['source'], 'config': parameters})
            self.config[name] = {'file': str(path.relative_to(self.data)), 'sha256': envelope['sha256']}
        self.save_config()
        def token(path, *args):
            earlier = path.name in ('research-trials.json', 'number_study.json', 'allocation_study.json')
            return {'signed_at': (self.now + timedelta(seconds=-1 if earlier else 1)).isoformat()}
        def stamp(path, *args):
            target = path.with_suffix(path.suffix + '.tsr')
            if not target.exists(): target.write_bytes(b'fixture signed bytes')
            return token(path)
        for name in ('src.trial_automation.verify_timestamp', 'src.research.timestamp.verify_timestamp',
                     'src.prospective_review.verify_timestamp', 'scripts.freeze_number_trial.verify_timestamp',
                     'scripts.freeze_ticket_trial.verify_timestamp'):
            p = patch(name, side_effect=token); p.start(); self.addCleanup(p.stop)
        p = patch('scripts.freeze_ticket_trial.stamp_file', side_effect=stamp); p.start(); self.addCleanup(p.stop)
        for name in ('scripts.freeze_number_trial.publication_stamp', 'scripts.freeze_ticket_trial.publication_stamp'):
            p = patch(name, side_effect=lambda path, *args: (stamp(path), None)); p.start(); self.addCleanup(p.stop)

    def save_config(self):
        (self.data / 'research-trials.json').write_text(json.dumps(self.config))

    def test_disabled_or_unconfigured_never_publishes(self):
        self.config['enabled'] = False; self.save_config()
        self.assertEqual(trial_tick(self.data)['status'], 'disabled')
        (self.data / 'research-trials.json').unlink()
        self.assertEqual(trial_tick(self.data)['status'], 'unconfigured')
        self.assertFalse((self.data/'research_runs/number-model-trial-v1').exists())

    def test_same_fixed_candidates_are_signed_once_and_all18_rows_are_pending(self):
        first = trial_tick(self.data, clock=lambda: self.now)
        self.assertEqual(first['status'], 'frozen'); self.assertEqual(first['verified_rows'], 18)
        before = {str(p.relative_to(self.data)): p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        again = trial_tick(self.data, clock=lambda: self.now)
        self.assertEqual(again['status'], 'already_frozen')
        self.assertEqual(before, {str(p.relative_to(self.data)): p.read_bytes() for p in self.data.rglob('*') if p.is_file()})
        rows = prospective_review(self.data)['periods'][0]['rows']
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(r['timing_eligible'] and r['status']=='pending' and r['summary']['covered_winner_count'] is None for r in rows))
        self.assertFalse(first['default_replacement_allowed'])

    def test_source_and_study_changes_stop_before_publication(self):
        original = dict(self.config['source']); self.config['source'][SOURCES[0]] = 'a'*64; self.save_config()
        with self.assertRaisesRegex(ValueError, '实现发生变化'): trial_tick(self.data, clock=lambda: self.now)
        self.config['source'] = original; self.config['number_study']['sha256'] = 'a'*64; self.save_config()
        with self.assertRaisesRegex(ValueError, '摘要或独立签署'): trial_tick(self.data, clock=lambda: self.now)
        self.assertFalse((self.data/'research_runs/number-model-trial-v1').exists())

    def test_unsigned_policy_and_outside_study_path_stop_before_publication(self):
        with patch('src.trial_automation.verify_timestamp', return_value=None):
            with self.assertRaisesRegex(ValueError, '配置缺少'): trial_tick(self.data, clock=lambda: self.now)
        self.config['number_study']['file'] = '../outside.json'; self.save_config()
        with self.assertRaisesRegex(ValueError, '须位于'): trial_tick(self.data, clock=lambda: self.now)

    def test_different_daily_parameters_cannot_reuse_the_original_trial_version(self):
        parent = self.data/'recommendations/daily/2020041.json'
        payload = read_checked(parent)['payload'];payload['settings']['research']['seed'] += 1
        parent.unlink();write_new(parent,payload)
        with self.assertRaisesRegex(ValueError,'研究参数与原封存研究不一致'):
            trial_tick(self.data,clock=lambda:self.now)
        self.assertFalse((self.data/'research_runs/number-model-trial-v1').exists())

    def test_cutoff_or_missing_parent_does_not_backfill(self):
        late = self.now.replace(hour=12)
        self.assertEqual(trial_tick(self.data, clock=lambda: late)['status'], 'missed_cutoff')
        self.assertFalse((self.data/'research_runs/number-model-trial-v1').exists())
        (self.data/'recommendations/daily/2020041.json').unlink()
        self.assertEqual(trial_tick(self.data, clock=lambda: self.now)['status'], 'waiting_for_daily')

    def test_lock_wait_does_not_extend_deadline(self):
        times = iter([self.now, self.now.replace(hour=12)])
        self.assertEqual(trial_tick(self.data, clock=lambda: next(times))['status'], 'missed_cutoff')
        self.assertFalse((self.data/'research_runs/number-model-trial-v1').exists())

    def test_complete_trials_are_readonly_after_cutoff_and_missing_signature_is_not_backfilled(self):
        trial_tick(self.data, clock=lambda: self.now)
        late = self.now.replace(hour=12)
        with patch('scripts.freeze_number_trial.publish') as publisher:
            self.assertEqual(trial_tick(self.data, clock=lambda: late)['status'], 'already_frozen')
            publisher.assert_not_called()
            model = self.data/'research_runs/number-model-trial-v1/2020041.json'
            def token(path, *args):
                return None if path == model else {'signed_at': (self.now+timedelta(seconds=1)).isoformat()}
            with patch('src.research.timestamp.verify_timestamp', side_effect=token):
                self.assertEqual(trial_tick(self.data, clock=lambda: late)['status'], 'missed_cutoff')
            publisher.assert_not_called()

    def test_one_family_failure_retains_success_and_recovers_without_replacing_archives(self):
        with patch('scripts.freeze_number_trial.publish', side_effect=OSError('temporary failure')):
            first = trial_tick(self.data, clock=lambda: self.now)
        self.assertEqual(first['status'], 'partial'); self.assertEqual(first['failed'][0]['family'], 'number_models')
        archived = {p: p.read_bytes() for p in (self.data/'recommendations/interactive').rglob('*') if p.is_file()}
        self.assertEqual(trial_tick(self.data, clock=lambda: self.now)['status'], 'frozen')
        self.assertTrue(all(p.read_bytes()==raw for p, raw in archived.items()))

    def test_research_failure_is_persisted_and_alerted_without_raising_into_daily_tick(self):
        with patch('src.trial_automation.trial_tick', side_effect=ValueError('rejected sources')):
            result = research_trial_tick(self.data)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(json.loads((self.data/'research-trials-status.json').read_text())['error'], 'rejected sources')
        self.assertTrue((self.data/'operations.sqlite3').exists())


if __name__ == '__main__': unittest.main()
