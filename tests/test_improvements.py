import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

from src.fetcher import DrawRecord, data_quality, next_issue, save_to_csv, sync_history, load_from_csv
from src.play_math import top_prize_prob, expected_fixed_prize_single
from src.play_plans import generate_single_multi
from src.play_store import save_play_plan, load_play, summarize_play, PlayRecord, insert_play, delete_play
from src.probability import portfolio_top, portfolio_probabilities
from src.operations import backup, restore
from src.operations import verify_tree
from src.research.engine import label_forecast, forecast_next
from src.research.validation import power_plan
from test_research import small_config, sample_history


class ImprovementTests(unittest.TestCase):
    def test_concurrent_writes_and_canonical_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'plays.json'
            plans = [generate_single_multi(4, f'2030{i+1:03d}', 2, 44) for i in range(24)]
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda p: save_play_plan(p, path), plans*2))
            self.assertEqual(sum(r.is_new for r in results), 24)
            self.assertEqual(len(load_play(path)), 24)
            record = load_play(path)[0]
            record.tickets = [t[::-1] for t in record.tickets[::-1]]
            self.assertFalse(insert_play(record, path).is_new)
            self.assertTrue(delete_play(record.id, path))
            self.assertEqual(len(load_play(path)), 23)

    def test_json_migration_is_one_time_and_preserves_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'legacy.json'
            original = Path(tmp)/'original.json'
            result = save_play_plan(generate_single_multi(4,'2030001',2,44), original)
            source.write_text(json.dumps([result.record.to_dict()]))
            self.assertEqual(load_play(source)[0].id, result.record.id)
            delete_play(result.record.id, source)
            self.assertEqual(load_play(source), [])
            self.assertTrue(source.exists())

    def test_top_probability_deduplicates_and_accounts_for_overlap(self):
        p = top_prize_prob(10)
        a = list(range(1,11))
        self.assertAlmostEqual(portfolio_top([a,a])['value'],p)
        b = list(range(2,12))
        from math import comb
        both = comb(69,9)/comb(80,20)
        self.assertAlmostEqual(portfolio_top([a,b])['value'],2*p-both)
        self.assertLess(portfolio_top([a,b])['value'],portfolio_top([a,list(range(11,21))])['value'])

    def test_any_probability_matches_single_ticket_and_shows_mc_uncertainty(self):
        result = portfolio_probabilities([[1,2,3,4]],4,32768)
        from src.math_model import hypergeometric_hit_prob
        exact = sum(hypergeometric_hit_prob(4,h) for h in (2,3,4))
        self.assertLess(abs(result['any_prize']['value']-exact),5*result['any_prize']['mc_standard_error'])
        self.assertAlmostEqual(result['expected_fixed_prize'],expected_fixed_prize_single(4))

    def test_sync_backfills_gaps_not_only_tail(self):
        rows=sample_history(50)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'draws.csv'
            save_to_csv(rows[:10]+rows[12:20],path)
            pages=[rows[35:],rows[20:35],rows[5:20],rows[:5]]
            with patch('src.fetcher.fetch_from_cwl',side_effect=pages):
                synced=sync_history(path,15)
            self.assertEqual(synced['new_count'],32)
            self.assertEqual(len(load_from_csv(path)),50)
            self.assertEqual(synced['quality']['missing_issues'],[])

    def test_bad_sync_does_not_overwrite_cache(self):
        rows=sample_history(10)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'draws.csv';save_to_csv(rows,path);previous=path.read_bytes()
            wrong=replace(rows[-1],numbers=frozenset(range(41,61)))
            with patch('src.fetcher.fetch_from_cwl',return_value=[wrong]):
                with self.assertRaises(ValueError): sync_history(path)
            self.assertEqual(path.read_bytes(),previous)

    def test_rollover_quality_and_exact_research_prize_baseline(self):
        rows=sample_history(40)
        with patch('src.fetcher.date') as today:
            today.today.return_value=date(2027,1,1)
            self.assertEqual(next_issue([replace(rows[-1],issue='2026351')]),'2027001')
        config=small_config()
        forecast=forecast_next(rows,'2020041',config)
        labeled=label_forecast(forecast,DrawRecord('2020041',date(2020,2,10),frozenset(range(1,21))),config)
        for group in labeled['variants'].values():
            self.assertAlmostEqual(group['matched_fixed_prize'],config.tickets*expected_fixed_prize_single(config.pick_n,labeled['issue']))
            self.assertGreaterEqual(group['matched_any_prize_mcse'],0)

    def test_consistent_backup_round_trip_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data';data.mkdir()
            save_play_plan(generate_single_multi(4,'2030001',2,44),data/'plays.json')
            (data/'config.json').write_text('{"master_seed":44}')
            status=backup(data,root/'backups')
            self.assertTrue(status['restore_verified'])
            restore(root/'backups'/status['archive'],root/'restored')
            self.assertEqual(len(load_play(root/'restored/plays.json')),1)
            manifest=json.loads((root/'restored/backup-manifest.json').read_text())
            (root/'restored/config.json').write_text('{}')
            with self.assertRaises(ValueError): verify_tree(root/'restored',manifest['files'])
            self.assertGreater(power_plan(effect=.1)['recommended_periods'],power_plan(effect=.3)['recommended_periods'])

    def test_rare_payout_tails_are_not_reported_as_significant_losses(self):
        from src.research.statistics import inference
        from src.research.config import ResearchConfig
        import numpy as np
        values=np.column_stack((np.linspace(-2,-1,120),np.linspace(-1,1,120)))
        results=inference(values,['fusion_adaptive/fixed_prize_lift','fusion_adaptive/pool_hit_lift'],ResearchConfig())['comparisons']
        self.assertIsNone(results['fusion_adaptive/fixed_prize_lift']['p_holm'])
        self.assertIsNotNone(results['fusion_adaptive/pool_hit_lift']['p_holm'])


if __name__=='__main__': unittest.main()
