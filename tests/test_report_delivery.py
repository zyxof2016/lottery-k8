import copy
import hashlib
import json
import unittest

from src.report_delivery import selected_period_view


class ReportDeliveryTests(unittest.TestCase):
    def report(self):
        return {'content_sha256': 'a'*64, 'automation': {'checked': 'now'},
                'summaries': [{'periods': 2}], 'calibration': {'common_periods': 2},
                'review_window': {'requested_limit': 120}, 'periods': [
                    {'issue': issue, 'status': status, 'draw_numbers': None if status == 'pending' else [1, 2],
                     'rows': [{'pool': {'id': issue}, 'ranked_numbers': list(range(1, 81))}],
                     'replacements': [{'hit_delta': None}], 'source_overlap': [{'common': [1]}]}
                    for issue, status in [('2026299', 'pending'), ('2026298', 'settled'), ('2026297', 'settled')]]}

    def test_projection_preserves_all_evidence_and_aggregates_without_mutation(self):
        report = self.report(); before = copy.deepcopy(report)
        view = selected_period_view(report)
        self.assertEqual(report, before)
        self.assertEqual(view['content_sha256'], report['content_sha256'])
        for field in ('summaries', 'calibration', 'review_window', 'automation'):
            self.assertEqual(view[field], report[field])
        self.assertEqual(view['delivery']['selected_issue'], '2026298')
        self.assertEqual(view['delivery']['omitted_detail_periods'], 2)
        for original, period in zip(report['periods'], view['periods']):
            self.assertEqual(period['draw_numbers'], original['draw_numbers'])
            if period['details_loaded']:
                self.assertEqual(period['rows'], original['rows'])
            else:
                self.assertIsNone(period['rows']); self.assertIsNone(period['replacements'])
                self.assertIsNone(period['source_overlap'])

    def test_requested_pending_old_and_outside_window_are_explicit(self):
        for issue in ('2026299', '2026297'):
            view = selected_period_view(self.report(), issue)
            self.assertEqual(view['delivery']['complete_issues'], [issue])
            self.assertIsNone(view['delivery']['selection_fallback'])
        fallback = selected_period_view(self.report(), '2026001')['delivery']
        self.assertEqual(fallback['selected_issue'], '2026298')
        self.assertEqual(fallback['requested_issue'], '2026001')
        self.assertEqual(fallback['selection_fallback'], 'requested_issue_outside_window')

    def test_empty_and_pending_only_reports_are_readable(self):
        report = self.report(); report['periods'] = []
        self.assertEqual(selected_period_view(report)['delivery']['complete_issues'], [])
        report['periods'] = self.report()['periods'][:1]
        self.assertEqual(selected_period_view(report)['delivery']['selected_issue'], '2026299')

    def test_view_hash_covers_selection_and_details_but_not_heartbeat(self):
        report = self.report(); view = selected_period_view(report)
        payload = {k: v for k, v in view.items() if k not in ('automation', 'delivery')}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        self.assertEqual(view['delivery']['view_content_sha256'], expected)
        report['automation']['checked'] = 'later'
        self.assertEqual(selected_period_view(report)['delivery']['view_content_sha256'], expected)
        self.assertNotEqual(selected_period_view(report, '2026297')['delivery']['view_content_sha256'], expected)

    def test_incomplete_duplicate_and_double_projected_reports_fail_closed(self):
        for issue in ('x', '2026298/../', ''):
            with self.assertRaises(ValueError): selected_period_view(self.report(), issue)
        report = self.report(); report['periods'][1]['issue'] = '2026299'
        with self.assertRaises(ValueError): selected_period_view(report)
        report = self.report(); report['periods'][0]['rows'] = None
        with self.assertRaises(ValueError): selected_period_view(report)
        with self.assertRaises(ValueError): selected_period_view(selected_period_view(self.report()))


if __name__ == '__main__': unittest.main()
