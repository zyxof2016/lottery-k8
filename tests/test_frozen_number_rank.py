import copy
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from src.fetcher import save_to_csv
from src.frozen_number_rank import SIZES, comparison_view, freeze_comparison
from src.live_review import daily_ledger
from src.recommendations import CHINA, daily_freeze, frozen_pool_catalog, issue_detail
from src.research.audit import read_checked
from src.research.engine import forecast_next
from test_research import sample_history, small_config


class FrozenNumberRankTests(unittest.TestCase):
    def setUp(self):
        self.records = sample_history(81)
        self.history, self.draw = self.records[:-1], self.records[-1]
        self.config = small_config(weight_window=40, top_k=30, pick_n=10, tickets=5)
        self.settings = {'research': self.config.to_dict(), 'efficiency_version': 4, 'cutoff_rank_research': True}
        self.now = datetime.combine(self.draw.draw_date, datetime.min.time(), tzinfo=CHINA) + timedelta(hours=10)

    def test_pre_draw_rank_uses_only_its_input_prefix_and_fixed_boundaries(self):
        forecast = forecast_next(self.history, self.draw.issue, self.config)
        frozen = freeze_comparison(self.history, forecast, self.config)
        self.assertEqual(frozen['training_periods'], 40)
        self.assertEqual(frozen['training_first_issue'], self.history[-40].issue)
        self.assertEqual(frozen['training_cutoff'], self.history[-1].issue)
        self.assertEqual(len(frozen['coefficients']), 3)
        with self.assertRaises(ValueError):
            freeze_comparison(self.records, forecast, self.config)
        original = forecast['variants']['fusion_adaptive']['fusion_ranking']
        self.assertEqual(set(frozen['ranking'][:30]), set(original[:30]))
        self.assertEqual(sorted(frozen['ranking']), list(range(1, 81)))
        self.assertEqual(freeze_comparison(self.history, forecast, self.config), frozen)

    def test_published_comparison_is_read_only_and_ledger_uses_timely_settled_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            path = data / 'recommendations/daily' / f'{self.draw.issue}.json'
            save_to_csv(self.history, data/'kl8_history.csv')
            self.assertEqual(daily_freeze(data, self.history, self.settings, clock=lambda: self.now)['status'], 'frozen')
            raw = path.read_bytes()
            pending = issue_detail(data, self.draw.issue)
            comparison = pending['frozen_number_comparison']
            self.assertEqual([p['size'] for p in comparison['pools']], list(SIZES))
            self.assertTrue(all(p['hit_delta'] is None for p in comparison['pools']))
            self.assertEqual(daily_ledger(data)['frozen_number_monitor']['eligible_periods'], 0)
            save_to_csv(self.records, data/'kl8_history.csv')
            with patch('src.frozen_number_rank.rolling_forecasts', side_effect=AssertionError('historical refit')):
                settled = issue_detail(data, self.draw.issue)
                with patch('src.recommendations.archive_review', side_effect=AssertionError('built diagnostic report')):
                    catalog = frozen_pool_catalog(data, self.draw.issue)
                fields = catalog['strategies'][0].keys()
                self.assertEqual(catalog['strategies'],
                    [{key: plan[key] for key in fields} for plan in settled['strategies']])
                self.assertEqual(settled['primary_recommendation'], pending['primary_recommendation'])
                self.assertEqual(settled['frozen_number_comparison']['ranking'], comparison['ranking'])
                for pool in settled['frozen_number_comparison']['pools']:
                    self.assertEqual(pool['original_hits'], len(self.draw.numbers.intersection(pool['original'])))
                    self.assertEqual(pool['candidate_hits'], len(self.draw.numbers.intersection(pool['candidate'])))
                    self.assertEqual(pool['hit_delta'], pool['candidate_hits'] - pool['original_hits'])
                self.assertEqual(daily_ledger(data)['frozen_number_monitor']['eligible_periods'], 0)
                with patch('src.live_review.verify_timestamp', return_value={'signed_at': self.now.isoformat()}):
                    monitor = daily_ledger(data)['frozen_number_monitor']
                    self.assertEqual(monitor['eligible_periods'], 1)
                    self.assertEqual(monitor['fitted_periods'], 1)
                    self.assertEqual(monitor['sizes'][2]['hit_delta'],
                                     settled['frozen_number_comparison']['pools'][2]['hit_delta'])
            self.assertEqual(path.read_bytes(), raw)
            payload = read_checked(path)['payload']
            corrupted = copy.deepcopy(payload)
            order = corrupted['frozen_number_comparison']['ranking']
            order[0], order[-1] = order[-1], order[0]
            with self.assertRaises(ValueError):
                comparison_view(corrupted, self.draw.numbers)
            payload.pop('frozen_number_comparison')
            self.assertIsNone(comparison_view(payload, self.draw.numbers))

    def test_insufficient_training_has_identical_pool_order(self):
        config = replace(self.config, weight_window=29)
        forecast = forecast_next(self.history, self.draw.issue, config)
        frozen = freeze_comparison(self.history, forecast, config)
        self.assertIsNone(frozen['coefficients'])
        self.assertEqual(frozen['ranking'], forecast['variants']['fusion_adaptive']['fusion_ranking'])

    def test_ordinary_daily_freeze_skips_failed_research_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            settings = {key: value for key, value in self.settings.items() if key != 'cutoff_rank_research'}
            with patch('src.frozen_number_rank.freeze_comparison', side_effect=AssertionError('unrequested fitting')):
                daily_freeze(data, self.history, settings, clock=lambda: self.now)
            archive = read_checked(data / 'recommendations/daily' / f'{self.draw.issue}.json')['payload']
            self.assertNotIn('frozen_number_comparison', archive)
            self.assertIn('efficiency:model:2', archive['efficiency'])
