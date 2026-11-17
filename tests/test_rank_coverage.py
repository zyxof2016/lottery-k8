from dataclasses import replace
from datetime import datetime, timezone
import json
from math import comb
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import rank_coverage as rc
from src.fetcher import save_to_csv
from src.recommendations import daily_freeze
from test_pool_cover import client_fixture
from test_research import sample_history, small_config


class RankCoverageTests(unittest.TestCase):
    def test_prefix_is_rank_of_kth_covered_winner(self):
        ranking = list(range(80, 0, -1))
        ranks, need = rc.coverage(ranking, set(range(1, 21)))
        self.assertEqual(ranks, list(range(61, 81)))
        self.assertEqual(need, {10: 70, 15: 75, 18: 78, 20: 80})

    def test_uniform_reference_is_exact(self):
        ref = rc.uniform_reference()
        self.assertAlmostEqual(ref['expected_prefix'][20], 20 * 81 / 21)
        self.assertAlmostEqual(ref['probability_prefix_at_most'][20][60], comb(60, 20) / comb(80, 20))
        self.assertEqual(ref['balls_for_all20_with_probability'][.5], 78)

    def test_rankings_never_use_the_target_or_later_draws(self):
        records = sample_history(170)
        config = small_config()
        before = {i: r for i, _, r in rc.rankings(records, config)}
        changed = records[:150] + [replace(r, numbers=frozenset(range(61, 81))) for r in records[150:]]
        after = {i: r for i, _, r in rc.rankings(changed, config)}
        for issue in [r.issue for r in records[:151] if r.issue in before]:
            self.assertEqual(before[issue], after[issue], issue)

    def test_report_covers_every_algorithm_and_next_issue(self):
        with tempfile.TemporaryDirectory() as directory:
            report, last, latest = rc.evaluate(sample_history(160), small_config(), Path(directory) / 'run')
        self.assertEqual(list(report['algorithms']), list(rc.ALGORITHMS))
        self.assertEqual(len(last['rankings']['fusion_adaptive']['winning_ranks']), 20)
        self.assertEqual(latest['status'], 'pending')
        self.assertTrue(all(sorted(v['ranking']) == list(range(1, 81)) for v in latest['rankings'].values()))

    def test_cache_is_rebuilt_only_when_history_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            records = sample_history(60)
            save_to_csv(records[:59], data / 'kl8_history.csv')
            (data / 'recommendations.json').write_text(json.dumps({'research': small_config().to_dict()}))
            first, _ = rc.cached(data)
            with patch('src.rank_coverage.rankings', side_effect=AssertionError('cache miss')):
                self.assertEqual(rc.cached(data)[0], first)
            save_to_csv(records, data / 'kl8_history.csv')
            second, matrix = rc.cached(data)
            self.assertEqual(second['issues'][-2], '2020060')
            self.assertEqual(len(list((data / 'rank_coverage').iterdir())), 1)
            self.assertEqual(matrix.shape, (len(second['issues']), len(rc.ALGORITHMS), 80))

    def test_algorithm_source_changes_invalidate_cached_rankings(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory); save_to_csv(sample_history(60), data / 'kl8_history.csv')
            (data / 'recommendations.json').write_text(json.dumps({'research': small_config().to_dict()}))
            with patch('src.rank_coverage.source_fingerprint', return_value='source-a'):
                first, _ = rc.cached(data)
            with patch('src.rank_coverage.source_fingerprint', return_value='source-b'):
                second, _ = rc.cached(data)
            self.assertNotEqual(first['algorithm_source_sha256'], second['algorithm_source_sha256'])
            self.assertEqual(len(list((data / 'rank_coverage').iterdir())), 1)

    def test_page_api_matches_frozen_fusion_and_lists_frozen_pools(self):
        with client_fixture() as (client, root, records), patch('src.web.review_api.DATA_ROOT', root):
            settings = {'research': small_config().to_dict(), 'efficiency_version': 4}
            daily_freeze(root, records, settings, clock=lambda: datetime(2020, 2, 10, 2, tzinfo=timezone.utc))
            overview = client.get('/api/recommendations/rank-coverage').json()
            self.assertEqual(overview['issues'][0], {'issue': '2020041', 'settled': False})
            view = client.get('/api/recommendations/rank-coverage/2020041').json()
            self.assertEqual(view['status'], 'pending')
            self.assertEqual(view['frozen_fusion'], {'available': True, 'matches_recomputed': True})
            settled = client.get('/api/recommendations/rank-coverage/' + overview['issues'][1]['issue']).json()
            self.assertEqual(len(settled['draw_numbers']), 20)
            self.assertTrue(all(a['need']['20'] == a['winning_ranks'][-1] for a in settled['algorithms']))
            pools = client.get('/api/recommendations/issues/2020041?archive=daily').json()['strategies']
            self.assertEqual(len(pools), 62)
            self.assertEqual(client.get('/api/recommendations/rank-coverage/2099001').status_code, 404)


if __name__ == '__main__':
    unittest.main()
