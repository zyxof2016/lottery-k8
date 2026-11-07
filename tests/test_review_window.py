from copy import deepcopy
import unittest

from src.review_window import review_window
from src.research.audit import digest


class ReviewWindowTests(unittest.TestCase):
    def fixtures(self, count=71):
        periods = [{'issue': str(2026001+i), 'status': 'settled'} for i in range(count-1)]
        periods.append({'issue': str(2026000+count), 'status': 'pending'})
        report = {'periods': list(reversed(periods)), 'content_sha256': 'original-report'}
        common = [r['issue'] for r in periods[:-1]]
        calibration = {'prospective_content_sha256': 'original-report', 'content_sha256': 'original-scores',
                       'common_issues': common, 'common_periods': len(common)}
        return report, calibration

    def test_larger_window_can_show_over_sixty_actual_observations_without_counting_pending(self):
        report, calibration = self.fixtures()
        before = deepcopy((report, calibration))
        result = review_window(report, calibration, 120)
        self.assertEqual(result['publication_periods'], 71)
        self.assertEqual(result['settled_publication_periods'], 70)
        self.assertEqual(result['pending_publication_periods'], 1)
        self.assertEqual(result['common_scored_periods'], 70)
        self.assertEqual(result['first_publication_issue'], '2026001')
        self.assertEqual(result['last_publication_issue'], '2026071')
        self.assertEqual(result['last_common_issue'], '2026070')
        self.assertEqual((report, calibration), before)
        self.assertEqual(result['content_sha256'], digest({k:v for k,v in result.items() if k!='content_sha256'}))

    def test_requested_limit_does_not_fabricate_missing_samples_or_hide_exclusions(self):
        report, calibration = self.fixtures(17)
        calibration['common_issues'] = calibration['common_issues'][1:]
        calibration['common_periods'] = 15
        for limit in (30, 60, 120):
            result = review_window(report, calibration, limit)
            self.assertEqual(result['requested_limit'], limit)
            self.assertEqual(result['publication_periods'], 17)
            self.assertEqual(result['common_scored_periods'], 15)
            self.assertEqual(result['first_common_issue'], '2026002')

    def test_pending_duplicates_missing_issues_and_wrong_count_cannot_enter_common_scope(self):
        for mutation in ('pending', 'duplicate', 'outside', 'count'):
            report, calibration = self.fixtures(3)
            if mutation == 'pending': calibration['common_issues'][-1] = '2026003'
            elif mutation == 'duplicate': calibration['common_issues'][-1] = '2026001'
            elif mutation == 'outside': calibration['common_issues'][-1] = '2025999'
            else: calibration['common_periods'] = 100
            with self.assertRaises(ValueError): review_window(report, calibration, 120)

    def test_conflicting_publication_scope_and_wrong_limits_fail_closed(self):
        report, calibration = self.fixtures(31)
        with self.assertRaises(ValueError): review_window(report, calibration, 30)
        for limit in (0, 121, True, '60'):
            with self.assertRaises(ValueError): review_window(report, calibration, limit)
        report['periods'][0]['issue'] = report['periods'][1]['issue']
        with self.assertRaises(ValueError): review_window(report, calibration, 120)
        report, calibration = self.fixtures(3)
        calibration['prospective_content_sha256'] = 'another-report'
        with self.assertRaises(ValueError): review_window(report, calibration, 120)

    def test_empty_window_retains_unknown_boundaries(self):
        report = {'periods': [], 'content_sha256': 'empty'}
        calibration = {'prospective_content_sha256': 'empty', 'content_sha256': 'empty-scores',
                       'common_issues': [], 'common_periods': 0}
        result = review_window(report, calibration, 120)
        self.assertEqual(result['publication_periods'], 0)
        self.assertEqual(result['common_scored_periods'], 0)
        self.assertIsNone(result['first_publication_issue'])
        self.assertIsNone(result['last_common_issue'])
