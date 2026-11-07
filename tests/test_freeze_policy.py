import copy
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src import native
from src.efficiency import efficiency_plans, partition_cover
from src.fetcher import save_to_csv
from src.freeze_policy import checked_primary, primary_recommendation
from src.recommendations import daily_freeze, issue_detail
from src.research.audit import read_checked
from src.research.engine import forecast_next, rolling_forecasts
from src.research.scoring import score_experts
from test_research import sample_history, small_config


class NextForecastTests(unittest.TestCase):
    def test_exact_reference_across_refits_windows_and_backends(self):
        records = sample_history(68)
        for rust in (False, True):
            if rust and not native.available():
                continue
            with patch.object(native, '_lib', native._lib if rust else None):
                for config in (small_config(), small_config(weight_window=1, refit_interval=7),
                               small_config(warmup=10, weight_window=100, refit_interval=9),
                               small_config(top_k=80, rescue_slots=0, weight_shrinkage=0)):
                    reference = {f['history_count']: f for f in rolling_forecasts(records, config)}
                    for n in (config.warmup, config.warmup+1, config.warmup+config.refit_interval, 67):
                        with self.subTest(rust=rust, config=config, length=n):
                            self.assertEqual(forecast_next(records[:n], records[n].issue, config), reference[n])

    def test_only_last_refit_window_is_scored_and_latest_labels_wait(self):
        records = sample_history(201)
        config = small_config(refit_interval=7, weight_window=13)
        with patch('src.research.engine.score_experts', wraps=score_experts) as scorer:
            first = forecast_next(records[:200], records[200].issue, config)
        self.assertEqual(scorer.call_count, 14)
        # Last refit is 198; 198/199 affect features but cannot refit weights yet.
        changed = records[:200]
        changed[198:] = [replace(r, numbers=frozenset(range(1, 21))) for r in changed[198:]]
        second = forecast_next(changed, records[200].issue, config)
        self.assertEqual(first['variants']['fusion_adaptive']['weights'], second['variants']['fusion_adaptive']['weights'])
        self.assertEqual(first['weight_training_cutoff'], records[197].issue)

    def test_omission_ages_keep_full_history_even_when_window_is_short(self):
        records = sample_history(60)
        records = [replace(r, numbers=frozenset(range(1, 21))) for r in records]
        records[0] = replace(records[0], numbers=frozenset(range(61, 81)))
        config = small_config(weight_window=1)
        expected = next(rolling_forecasts(records, config, future_issue='2020061', emit_from=60))
        self.assertEqual(forecast_next(records, '2020061', config), expected)

    def test_insufficient_known_target_and_bad_order_rejected(self):
        records = sample_history(40)
        for rows, issue in ((records[:5], '2020041'), (records, records[-1].issue),
                            (records, 'bad'), (records[::-1], '2020041')):
            with self.assertRaises(ValueError):
                forecast_next(rows, issue, small_config())


class FreezePolicyTests(unittest.TestCase):
    def setUp(self):
        self.records = sample_history(40)
        self.config = small_config(top_k=30, pick_n=10, tickets=5)
        self.forecast = forecast_next(self.records, '2020041', self.config)
        self.plans = efficiency_plans(self.forecast, self.config.seed, 4)

    def test_primary_uses_four_bets_40_unique_and_retains_all_original_numbers(self):
        p = primary_recommendation(self.forecast, self.plans)
        self.assertEqual(p['strategy'], 'efficiency:model:4')
        self.assertEqual((p['bets'], p['cost'], p['coverage'], p['repeated_positions']), (4, 8, 40, 0))
        self.assertTrue(p['preserves_baseline_union'])
        self.assertTrue(p['attains_capacity'])
        self.assertEqual(p['dropped_numbers'], [])
        self.assertEqual(len(p['added_numbers']), 10)
        self.assertEqual(p['tickets'], self.plans[p['strategy']]['tickets'])
        self.assertFalse(p['prediction_advantage_established'])
        self.assertEqual(p, primary_recommendation(self.forecast, dict(reversed(list(self.plans.items())))))

    def test_uniform_and_prize_objectives_cannot_win_primary(self):
        plans = {k:v for k,v in self.plans.items() if k == 'efficiency:compact' or v['basis'] != 'model'}
        p = primary_recommendation(self.forecast, plans)
        self.assertEqual(p['strategy'], 'efficiency:compact')
        self.assertEqual((p['bets'], p['coverage']), (3, 30))

    def test_budget_never_forces_original_numbers_out(self):
        f = copy.deepcopy(self.forecast)
        f['variants']['fusion_adaptive']['tickets'] = partition_cover(list(range(1, 51)))
        p = primary_recommendation(f, {})
        self.assertTrue(p['fallback'])
        self.assertFalse(p['within_budget'])
        self.assertEqual(p['dropped_numbers'], [])
        self.assertEqual((p['bets'], p['coverage']), (5, 50))

    def test_future_archive_primary_is_immutable_and_read_does_not_reforecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            save_to_csv(self.records, data/'kl8_history.csv')
            settings = {'research': self.config.to_dict(), 'efficiency_version': 4}
            clock = lambda: datetime(2020, 2, 10, 2, tzinfo=timezone.utc)
            self.assertEqual(daily_freeze(data, self.records, settings, clock=clock)['strategies'], 62)
            path = data/'recommendations/daily/2020041.json'
            raw = path.read_bytes()
            payload = read_checked(path)['payload']
            p = checked_primary(payload)
            with patch('src.recommendations.forecast_next', side_effect=AssertionError('cannot reforecast')):
                detail = issue_detail(data, '2020041')
                self.assertEqual(detail['primary_recommendation'], p)
                self.assertEqual(detail['strategy'], p['strategy'])
                self.assertEqual(daily_freeze(data, self.records, {}, clock=clock)['status'], 'already_frozen')
            self.assertEqual(path.read_bytes(), raw)
            payload.pop('primary_recommendation')
            self.assertIsNone(checked_primary(payload))

    def test_reader_rejects_primary_disagreeing_with_actual_frozen_tickets(self):
        p = primary_recommendation(self.forecast, self.plans)
        payload = {'kind': 'daily', 'issue': '2020041', 'data_cutoff': '2020040',
                   'forecast': self.forecast, 'efficiency': self.plans, 'primary_recommendation': p}
        checked_primary(payload)
        for key, value in (('tickets', [[1]*10]), ('strategy', 'missing'), ('numbers', []), ('cost', 0), ('data_cutoff', '2020041')):
            changed = copy.deepcopy(payload)
            changed['primary_recommendation'][key] = value
            with self.assertRaises(ValueError):
                checked_primary(changed)

    def test_primary_loss_review_does_not_follow_a_different_selected_strategy(self):
        from src.fetcher import DrawRecord
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp); save_to_csv(self.records, data/'kl8_history.csv')
            now = datetime(2020, 2, 10, 2, tzinfo=timezone.utc)
            daily_freeze(data, self.records, {'research': self.config.to_dict(), 'efficiency_version': 4}, clock=lambda:now)
            save_to_csv([*self.records, DrawRecord('2020041', now.date(), frozenset(range(1,21)))], data/'kl8_history.csv')
            raw = (data/'recommendations/daily/2020041.json').read_bytes()
            with patch('src.recommendations.forecast_next', side_effect=AssertionError('cannot reforecast')):
                primary = issue_detail(data,'2020041')['primary_review']
                other = issue_detail(data,'2020041',strategy='efficiency:uniform:2')
            self.assertEqual(primary, other['primary_review'])
            self.assertNotEqual(primary['strategy'],other['strategy'])
            self.assertEqual(primary['covered_winner_count']+primary['missed_winner_count'],20)
            self.assertEqual((data/'recommendations/daily/2020041.json').read_bytes(),raw)


if __name__ == '__main__':
    unittest.main()
