from copy import deepcopy
from math import log
import unittest

from src.model_calibration import calibration_review
from src.prospective_review import MODELS
from src.research.audit import digest


class ModelCalibrationTests(unittest.TestCase):
    def period(self, issue='2026294', pending=False):
        draw = None if pending else list(range(1, 21))
        rows = []
        for name in MODELS:
            for size in (20, 30, 40):
                rows.append({'key': f'number:{name}:{size}', 'family': 'number_model', 'size': size,
                    'issue': issue, 'eligible': not pending, 'timing_eligible': True,
                    'source_sha256': 'frozen:'+issue, 'raw_file': '/original/'+issue,
                    'ranked_numbers': [{'number': n, 'rank': n, 'score_estimate': .25,
                        'draw_hit': None if pending else n in draw} for n in range(1, 81)]})
        return {'issue': issue, 'status': 'pending' if pending else 'settled', 'draw_numbers': draw, 'rows': rows}

    def report(self, *periods):
        value = {'periods': list(periods)}
        return {**value, 'content_sha256': digest(value)}

    def test_uniform_scores_are_exactly_the_reference_and_three_sizes_count_once(self):
        report = self.report(self.period())
        before = deepcopy(report)
        audit = calibration_review(report)
        self.assertEqual(audit['common_periods'], 1)
        self.assertEqual(audit['common_issues'], ['2026294'])
        for model in audit['summaries']:
            self.assertEqual(model['periods'], 1)
            self.assertEqual(model['mean_brier'], .1875)
            self.assertEqual(model['brier_delta_from_uniform'], 0)
            self.assertAlmostEqual(model['mean_log_loss'], -(.25*log(.25)+.75*log(.75)))
            self.assertEqual(model['mean_top11_hits'], 11)
            self.assertEqual(model['flat_score_periods'], 1)
            self.assertEqual(model['trace'][0]['source_sha256'], 'frozen:2026294')
        self.assertEqual(before, report)
        self.assertEqual(audit['prospective_content_sha256'], report['content_sha256'])
        self.assertEqual(audit['content_sha256'], digest({k: v for k, v in audit.items() if k != 'content_sha256'}))
        self.assertFalse(audit['promotion_allowed'])
        self.assertIsNone(audit['inference'])

    def test_probability_scores_use_all_eighty_labels_and_preserve_the_original_ranking(self):
        p = self.period()
        target = p['rows'][0]
        for r in target['ranked_numbers']:
            r['score_estimate'] = .4 if r['number'] <= 20 else .2
        audit = calibration_review(self.report(p))
        model = audit['summaries'][0]
        self.assertAlmostEqual(model['mean_brier'], (20*.6**2+60*.2**2)/80)
        self.assertAlmostEqual(model['mean_log_loss'], -(20*log(.4)+60*log(.8))/80)
        self.assertEqual(model['flat_score_periods'], 0)
        self.assertEqual(model['trace'][0]['top11_numbers'], list(range(1, 12)))

    def test_pending_results_are_unknown_and_chronological_common_window_is_fixed(self):
        pending = self.period('2026295', pending=True)
        audit = calibration_review(self.report(pending, self.period('2026294'), self.period('2026293')))
        self.assertEqual(audit['common_issues'], ['2026293', '2026294'])
        self.assertEqual(audit['common_periods'], 2)
        self.assertEqual(audit['pending_periods'], 1)
        for row in audit['periods'][0]['models'].values():
            self.assertIsNone(row['brier'])
            self.assertIsNone(row['log_loss'])
            self.assertIsNone(row['top11_hits'])
            self.assertTrue(row['flat'])

    def test_excluded_missing_model_and_missing_probability_exclude_the_whole_common_period(self):
        cases = []
        excluded = self.period(); excluded['rows'][0]['eligible'] = False
        cases.append(excluded)
        missing = self.period(); missing['rows'] = [r for r in missing['rows'] if r['key'] != 'number:transition_ridge:20']
        cases.append(missing)
        no_scores = self.period()
        for row in no_scores['rows'][0]['ranked_numbers']:
            row.pop('score_estimate')
        cases.append(no_scores)
        for period in cases:
            audit = calibration_review(self.report(period))
            self.assertEqual(audit['common_periods'], 0)
            self.assertEqual(audit['unscored_settled_periods'], 1)
            self.assertTrue(audit['periods'][0]['exclusion_reasons'])
            for model in audit['summaries']:
                self.assertIsNone(model['mean_brier'])
                self.assertIsNone(model['mean_top11_hits'])

    def test_source_label_and_status_mismatches_fail_instead_of_reporting_a_mixed_audit(self):
        for change in ('source', 'label', 'status', 'duplicate'):
            p = self.period()
            if change == 'source': p['rows'][0]['source_sha256'] = 'different-publication'
            elif change == 'label': p['rows'][0]['ranked_numbers'][0]['draw_hit'] = False
            elif change == 'status': p['status'] = 'pending'
            else: p['rows'].append(deepcopy(p['rows'][0]))
            with self.assertRaises(ValueError):
                calibration_review(self.report(p))

    def test_partial_nonfinite_wrong_sum_and_rank_inconsistent_scores_are_rejected(self):
        for change in ('missing', 'nan', 'bool', 'sum', 'ranking'):
            p = self.period(); numbers = p['rows'][0]['ranked_numbers']
            if change == 'missing': numbers[0].pop('score_estimate')
            elif change == 'nan': numbers[0]['score_estimate'] = float('nan')
            elif change == 'bool': numbers[0]['score_estimate'] = True
            elif change == 'sum': numbers[0]['score_estimate'] = .3
            else: numbers[0]['score_estimate'] = .2; numbers[1]['score_estimate'] = .3
            with self.assertRaises(ValueError):
                calibration_review(self.report(p))

    def test_absent_forecasts_are_not_reconstructed_or_scored_zero(self):
        audit = calibration_review({'periods': []})
        self.assertFalse(audit['available'])
        self.assertEqual(audit['common_periods'], 0)
        self.assertIsNone(audit['prospective_content_sha256'])
        self.assertTrue(all(r['mean_brier'] is None for r in audit['summaries']))
