import json
import tempfile
import unittest
from pathlib import Path

from src import rank_coverage as rc
from src.cover_rank import CoverRanker
from src.fetcher import save_to_csv
from src.full_history_rank import NAME, _fit
from test_research import sample_history, small_config


class FullHistoryRankTests(unittest.TestCase):
    def test_fit_keeps_every_settled_draw_and_leaves_the_pending_draw_out(self):
        records = sample_history(80)
        config = small_config()
        future = f'{int(records[-1].issue) + 1:07d}'
        bundle = _fit(records, config, future)
        self.assertGreater(bundle['training_periods'], config.weight_window)
        self.assertEqual(bundle['training_cutoff'], records[-1].issue)
        self.assertEqual(bundle['training_first_issue'] < records[-1].issue, True)
        self.assertEqual(sorted(bundle['rankings'][future]), list(range(1, 81)))
        self.assertEqual(CoverRanker(config).history.maxlen, config.weight_window)
        self.assertEqual(bundle['name'], NAME)

    def test_issue_view_shows_the_fit_without_adding_it_to_the_causal_report(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            save_to_csv(sample_history(60), data / 'kl8_history.csv')
            (data / 'recommendations.json').write_text(json.dumps({'research': small_config().to_dict()}))
            overview = rc.overview(data)
            pending = overview['issues'][0]['issue']
            settled = overview['issues'][1]['issue']
            self.assertNotIn(NAME, overview['report']['algorithms'])
            current = rc.issue_view(data, pending)
            self.assertFalse(current['observational']['includes_viewed_draw'])
            self.assertEqual(current['observational']['label'], '全历史拟合·全覆盖（仅观察）')
            self.assertEqual(sorted(current['observational']['ranking']), list(range(1, 81)))
            self.assertEqual(len(current['algorithms']), len(rc.ALGORITHMS))
            past = rc.issue_view(data, settled)
            self.assertTrue(past['observational']['includes_viewed_draw'])
            self.assertEqual(past['observational']['need'][20], past['observational']['winning_ranks'][-1])
            self.assertIn('样本内', past['observational']['note'])
