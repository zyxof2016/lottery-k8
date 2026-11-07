import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from src.fetcher import DrawRecord
from src.research.audit import confirm, freeze_protocol, publish_forecast, verify_registry
from test_research import sample_history, small_config


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / 'protocol'
        self.records = sample_history(40)
        self.config = small_config()
        self.now = datetime(2030, 1, 1, tzinfo=timezone.utc)
        self.schedule = [{'issue': str(2020041 + i), 'deadline': (self.now + timedelta(days=i + 1)).isoformat()}
                         for i in range(3)]
        freeze_protocol(self.records, self.config, self.schedule, self.directory, clock=lambda: self.now)

    def test_freeze_rejects_known_draws_and_existing_directory(self):
        with self.assertRaises(ValueError):
            freeze_protocol(self.records, self.config,
                            [{'issue': self.records[-1].issue, 'deadline': self.schedule[0]['deadline']}],
                            Path(self.temp.name) / 'bad', clock=lambda: self.now)
        with self.assertRaises(FileExistsError):
            freeze_protocol(self.records, self.config, self.schedule, self.directory, clock=lambda: self.now)

    def test_publish_blocks_late_duplicate_and_known_issue(self):
        publish_forecast(self.records, '2020041', self.directory, clock=lambda: self.now + timedelta(hours=1))
        with self.assertRaises(ValueError):
            publish_forecast(self.records, '2020041', self.directory, clock=lambda: self.now + timedelta(hours=2))
        with self.assertRaises(ValueError):
            publish_forecast(self.records, '2020042', self.directory, clock=lambda: self.now + timedelta(days=3))
        future_known = self.records + [DrawRecord('2020042', self.now.date(), frozenset(range(1, 21)))]
        with self.assertRaises(ValueError):
            publish_forecast(future_known, '2020042', self.directory, clock=lambda: self.now + timedelta(hours=2))

    def test_detects_tampering_and_changed_source(self):
        path = self.directory / 'protocol.json'
        value = json.loads(path.read_text())
        value['payload']['config']['seed'] += 1
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            verify_registry(self.directory)

    def test_changed_code_or_environment_cannot_continue_confirmation(self):
        with patch('src.research.audit.source_snapshot', return_value={}):
            with self.assertRaises(ValueError):
                verify_registry(self.directory)
        with patch('src.research.audit.environment_snapshot', return_value={}):
            with self.assertRaises(ValueError):
                verify_registry(self.directory)

    def test_confirmation_waits_and_reports_missing_publications(self):
        with self.assertRaises(ValueError):
            confirm(self.records, self.directory, clock=lambda: self.now)
        publish_forecast(self.records, '2020041', self.directory, clock=lambda: self.now + timedelta(hours=1))
        records = self.records + [DrawRecord(row['issue'], (self.now + timedelta(days=i + 1)).date(),
                                            frozenset(range(1, 21))) for i, row in enumerate(self.schedule)]
        report = confirm(records, self.directory, clock=lambda: self.now + timedelta(days=4))
        self.assertEqual(report['mode'], 'incomplete_confirmation_diagnostic_only')
        self.assertEqual(report['audit']['missing_issues'], ['2020042', '2020043'])
        self.assertFalse(report['audit']['independent_timestamp_verified'])

    def test_full_publish_and_confirm_use_saved_predictions(self):
        records = list(self.records)
        for i, row in enumerate(self.schedule):
            publish_forecast(records, row['issue'], self.directory,
                             clock=lambda i=i: self.now + timedelta(days=i, hours=1))
            records.append(DrawRecord(row['issue'], (self.now + timedelta(days=i + 1)).date(),
                                      frozenset(range(1 + i, 21 + i))))
        registry = verify_registry(self.directory)
        self.assertEqual(registry['published'], 3)
        with patch('src.research.audit.forecast_next', side_effect=AssertionError('cannot regenerate')):
            report = confirm(records, self.directory, clock=lambda: self.now + timedelta(days=4))
        self.assertEqual(report['periods'], 3)
        self.assertTrue(report['audit']['complete_publication'])
        self.assertEqual(report['mode'], 'locally_frozen_confirmation')
        with patch('src.research.audit.ReportAccumulator.finish', side_effect=AssertionError('cannot retest')):
            self.assertEqual(confirm(records, self.directory, clock=lambda: self.now + timedelta(days=4)), report)
        changed = list(records)
        changed[-1] = DrawRecord(changed[-1].issue, changed[-1].draw_date, frozenset(range(41, 61)))
        with self.assertRaises(ValueError):
            confirm(changed, self.directory, clock=lambda: self.now + timedelta(days=4))


if __name__ == '__main__':
    unittest.main()
