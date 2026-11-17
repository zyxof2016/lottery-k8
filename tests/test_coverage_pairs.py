from collections import Counter
from copy import deepcopy
from itertools import combinations
from math import comb
import unittest

from src.coverage_pairs import coverage_pair_review, difference_counts, uniform_interval
from src.research.audit import digest


class CoveragePairTests(unittest.TestCase):
    def report(self, pending=False):
        draw = None if pending else list(range(1, 21))
        pools = {'uniform:20': list(range(11, 31)), 'model:20': list(range(1, 21)),
                 'number:marginal_eb:20': list(range(21, 41))}
        rows = [{'key': key, 'label': key, 'issue': '2026299', 'size': 20,
                 'pool': {'numbers': numbers}, 'eligible': not pending, 'timing_eligible': True,
                 'summary': {'cost': 4, 'covered_winner_count': None if pending else len(set(numbers) & set(draw))},
                 'source_sha256': key, 'raw_file': '/original/'+key}
                for key, numbers in pools.items()]
        return {'content_sha256': 'original', 'periods': [{'issue': '2026299',
                'status': 'pending' if pending else 'settled', 'draw_numbers': draw, 'rows': rows}]}

    def test_exact_difference_counts_match_exhaustive_draws_and_overlap_cancellation(self):
        for swapped in range(5):
            a = set(range(swapped)); b = set(range(swapped, 2*swapped))
            expected = Counter(len(set(draw) & a)-len(set(draw) & b) for draw in combinations(range(8), 3))
            actual = dict(difference_counts(swapped, 8, 3))
            self.assertEqual(actual, expected)
            self.assertEqual(sum(actual.values()), comb(8, 3))
            self.assertTrue(all(actual[d] == actual[-d] for d in actual))

    def test_all_production_overlap_intervals_have_at_least_95_percent_mass_and_correct_variance(self):
        denominator = comb(80, 20)
        for swapped in range(41):
            counts = dict(difference_counts(swapped)); interval = uniform_interval(swapped)
            self.assertEqual(sum(counts.values()), denominator)
            mass = sum(c for d, c in counts.items() if interval['lower'] <= d <= interval['upper'])
            self.assertGreaterEqual(mass*20, denominator*19)
            variance = sum(d*d*c for d, c in counts.items())/denominator
            self.assertAlmostEqual(variance, interval['standard_deviation']**2)
        self.assertEqual(uniform_interval(0)['lower'], 0)
        self.assertEqual(uniform_interval(0)['upper'], 0)

    def test_attribution_matches_hit_difference_and_never_changes_the_source(self):
        report = self.report(); original = deepcopy(report); audit = coverage_pair_review(report)
        row = audit['periods'][0]['rows'][0]
        self.assertEqual(row['shared_hits'], 10)
        self.assertEqual(row['overlap_count'], 10)
        self.assertEqual(row['rescued_winners'], list(range(1, 11)))
        self.assertEqual(row['lost_winners'], [])
        self.assertEqual(row['hit_delta'], row['candidate_hits']-row['uniform_hits'])
        self.assertEqual(row['hit_delta'], len(row['rescued_winners'])-len(row['lost_winners']))
        self.assertEqual(audit['summaries'][0]['wins'], 1)
        self.assertEqual(report, original)
        self.assertFalse(audit['promotion_allowed']); self.assertIsNone(audit['inference'])
        self.assertEqual(audit['prospective_content_sha256'], 'original')
        self.assertEqual(audit['content_sha256'], digest({k: v for k, v in audit.items() if k != 'content_sha256'}))

    def test_pending_and_excluded_sources_do_not_become_zero_or_enter_summary(self):
        pending = coverage_pair_review(self.report(pending=True))
        self.assertEqual(pending['summaries'], [])
        self.assertTrue(all(r['hit_delta'] is None and r['rescued_winners'] is None for r in pending['periods'][0]['rows']))
        report = self.report(); report['periods'][0]['rows'][0]['eligible'] = False
        excluded = coverage_pair_review(report)
        self.assertEqual(excluded['summaries'], [])
        self.assertTrue(all(r['status'] == 'excluded' for r in excluded['periods'][0]['rows']))

    def test_same_numbers_tie_without_manufacturing_a_selection_gain(self):
        report = self.report(); period = report['periods'][0]
        period['rows'][1]['pool']['numbers'] = list(range(11, 31))
        period['rows'][1]['summary']['covered_winner_count'] = 10
        row = coverage_pair_review(report)['periods'][0]['rows'][0]
        self.assertEqual(row['hit_delta'], 0); self.assertEqual(row['swapped_count'], 0)
        self.assertEqual(row['rescued_winners'], []); self.assertEqual(row['lost_winners'], [])

    def test_bad_budgets_pools_labels_and_duplicate_periods_fail_closed(self):
        for kind in ('budget', 'pool', 'hit', 'duplicate', 'draw', 'status'):
            report = self.report(); period = report['periods'][0]
            if kind == 'budget': period['rows'][1]['summary']['cost'] = 22
            if kind == 'pool': period['rows'][1]['pool']['numbers'][0] = 2
            if kind == 'hit': period['rows'][1]['summary']['covered_winner_count'] = 0
            if kind == 'duplicate': report['periods'].append(deepcopy(period))
            if kind == 'draw': period['draw_numbers'][0] = 2
            if kind == 'status': period['status'] = 'pending'
            with self.assertRaises(ValueError, msg=kind): coverage_pair_review(report)
        with self.assertRaises(ValueError): coverage_pair_review({**self.report(), 'delivery': {}})

    def test_missing_source_is_absent_and_distinct_sizes_are_not_counted_as_extra_periods(self):
        report = self.report(); period = report['periods'][0]
        for row in deepcopy(period['rows'][:2]):
            row.update(key=row['key'].replace(':20', ':30'), size=30)
            row['pool']['numbers'] = list(range(1, 31)); row['summary'].update(cost=6, covered_winner_count=20)
            period['rows'].append(row)
        audit = coverage_pair_review(report)
        self.assertEqual(len(audit['summaries']), 3)
        self.assertTrue(all(r['periods'] == 1 for r in audit['summaries']))
        period['rows'] = [r for r in period['rows'] if not r['key'].startswith('uniform:')]
        self.assertEqual(coverage_pair_review(report)['periods'][0]['rows'], [])

    def test_invalid_sampling_dimensions_are_rejected(self):
        for args in ((True,), (-1,), (41,), (1, 8, 9), (1, 8, -1)):
            with self.assertRaises(ValueError): difference_counts(*args)


if __name__ == '__main__': unittest.main()
