import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from src.fetcher import DrawRecord, save_to_csv
from src.play_math import expand_compound, expand_dantuo
from src.recommendations import (archive_interactive, daily_freeze, issue_detail, issue_index,
    review_tickets, saved_provenance, settle_archives, timestamp_pending)
from src.research.audit import read_checked
from test_research import sample_history, small_config


class TicketReviewTests(unittest.TestCase):
    def test_coverage_is_not_per_ticket_prize(self):
        tickets = [list(range(i + 1, i + 11)) for i in range(0, 80, 10)]
        draw = [i + j for i in range(0, 80, 10) for j in (1, 2)] + [3, 13, 23, 33]
        r = review_tickets(tickets, draw)
        self.assertEqual(r['summary']['coverage_count'], 80)
        self.assertEqual(r['summary']['covered_winner_count'], 20)
        self.assertEqual(r['summary']['prize_tickets'], 0)
        self.assertEqual(r['summary']['max_ticket_hits'], 3)
        self.assertEqual(r['summary']['repeated_number_positions'], 0)
        self.assertEqual(len(r['numbers']), 80)

    def test_complete_compound_and_dantuo_exposure_not_preview(self):
        tickets = expand_compound(9, list(range(1, 12)))
        r = review_tickets(tickets)
        self.assertEqual(r['summary']['bets'], 55)
        self.assertEqual(r['summary']['total_number_positions'], 495)
        self.assertEqual(r['summary']['repeated_number_positions'], 484)
        self.assertTrue(all(n['ticket_exposure'] == 45 for n in r['numbers'][:11]))
        r = review_tickets(expand_dantuo(7, [1, 2], list(range(3, 15))))
        self.assertEqual(r['summary']['bets'], 792)
        self.assertEqual(r['numbers'][0]['ticket_exposure'], 792)
        self.assertEqual(r['numbers'][2]['ticket_exposure'], 330)
        self.assertEqual(r['summary']['total_number_positions'], 5544)
        self.assertIsNone(r['summary']['prize_tickets'])
        self.assertTrue(all(n['draw_hit'] is None for n in r['numbers']))

    def test_mixed_prizes_zero_hits_and_repeated_tickets(self):
        r = review_tickets([[21,22,23,24,25,26,27], [1,2,21,22], [1,2,21,22]], range(1,21))
        self.assertEqual(r['summary']['fixed_prize'], 8.)
        self.assertEqual(r['summary']['prize_tickets'], 3)
        self.assertEqual(r['summary']['duplicate_tickets'], 1)
        self.assertEqual(r['numbers'][0]['ticket_exposure'], 2)
        self.assertEqual(r['summary']['missed_winners_by_reason'], {'historical_evidence_unavailable':18})

    def test_old_post_draw_records_not_mislabeled_pre_draw(self):
        draw = DrawRecord('2026154', datetime(2026,6,14).date(), frozenset(range(1,21)))
        self.assertEqual(saved_provenance({'created_at':'2026-09-24T10:57:05+08:00'},draw),'saved_after_draw_date')
        self.assertEqual(saved_provenance({'created_at':'2026-06-14T18:00:00+08:00'},draw),'local_time_only_not_independently_verified')


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.records = sample_history(40)
        self.now = datetime(2020,2,10,2,tzinfo=timezone.utc)
        self.settings = {'research':small_config().to_dict(),'independent_timestamp':False,'preset_number_mode':'fixed'}
        self.clock = lambda:self.now
        save_to_csv(self.records,self.data/'kl8_history.csv')

    def freeze(self):
        return daily_freeze(self.data,self.records,self.settings,clock=self.clock)

    def test_daily_idempotent_future_only_and_expired_not_backfilled(self):
        result = self.freeze()
        self.assertEqual(result['strategies'],39)
        path = self.data/'recommendations/daily/2020041.json'
        original = path.read_bytes()
        self.assertEqual(self.freeze()['status'],'already_frozen')
        self.assertEqual(path.read_bytes(),original)
        p = read_checked(path)['payload']
        self.assertLess(p['data_cutoff'],p['issue'])
        self.assertFalse(p['schedule_verified'])
        self.assertEqual(p['audit_scope'],'operational_archive_not_preregistered_confirmation')
        self.now += timedelta(days=1)
        self.assertEqual(self.freeze()['status'],'already_frozen')
        with tempfile.TemporaryDirectory() as missing:
            self.now = datetime(2020,2,10,12,tzinfo=timezone.utc)
            self.assertEqual(daily_freeze(Path(missing),self.records,self.settings,clock=self.clock)['status'],'missed_cutoff')
            self.assertFalse((Path(missing)/'recommendations/daily/2020041.json').exists())

    def test_review_uses_saved_forecast_and_detects_outcome_changes(self):
        self.freeze()
        draw = DrawRecord('2020041',self.now.date(),frozenset(range(1,21)))
        records = self.records+[draw]
        save_to_csv(records,self.data/'kl8_history.csv')
        with patch('src.recommendations.forecast_next',side_effect=AssertionError('no retrospective generation')):
            self.assertEqual(settle_archives(self.data,records,clock=self.clock),1)
            self.assertEqual(settle_archives(self.data,records,clock=self.clock),0)
            response = issue_detail(self.data,'2020041')
        self.assertEqual(len(response['detail']['numbers']),80)
        self.assertEqual(sum(n['draw_hit'] for n in response['detail']['numbers']),20)
        self.assertTrue(response['provenance']['review_persisted'])
        self.assertFalse(response['provenance']['independent_timestamp_verified'])
        self.assertEqual(len(response['detail']['expert_weights']),7)
        changed = DrawRecord(draw.issue,draw.draw_date,frozenset(range(21,41)))
        with self.assertRaises(ValueError):
            settle_archives(self.data,self.records+[changed])

    def test_interactive_dedup_preserves_full_compound_and_known_outcome_flag(self):
        plan = {'mode':'compound','pick_n':9,'issue':'2020040','compound_numbers':list(range(1,12)),
                'tickets':expand_compound(9,list(range(1,12)))[:20], 'strategy_name':'custom','number_mode':'fixed'}
        first = archive_interactive(self.data,plan,self.records,clock=self.clock)
        self.assertEqual(first,archive_interactive(self.data,plan,self.records,clock=self.clock))
        self.assertTrue(first['known_outcome_at_generation'])
        response = issue_detail(self.data,'2020040','interactive:'+first['archive_id'])
        self.assertEqual(len(response['detail']['tickets']),55)
        self.assertTrue(response['provenance']['known_outcome_at_generation'])
        with patch('src.recommendations.stamp_file') as stamp:
            timestamp_pending(self.data,self.records,clock=self.clock)
            stamp.assert_not_called()

    def test_missing_period_is_explicit_and_tampering_is_rejected(self):
        self.assertTrue(issue_detail(self.data,'2020001')['missing'])
        self.assertTrue(issue_index(self.data)['issues'][0]['missing_auto_archive'])
        self.freeze()
        path = self.data/'recommendations/daily/2020041.json'
        content = json.loads(path.read_text());content['payload']['forecast']['variants']['fusion_adaptive']['tickets'][0][0]=80
        path.write_text(json.dumps(content))
        with self.assertRaises(ValueError):
            issue_detail(self.data,'2020041')

    def test_timestamp_failures_and_expiry_preserve_original_archive(self):
        self.freeze()
        path = self.data/'recommendations/daily/2020041.json'
        original = path.read_bytes()
        with patch('src.recommendations.stamp_file',side_effect=ValueError('TSA temporarily unavailable')):
            result = timestamp_pending(self.data,self.records,clock=self.clock)
        self.assertEqual(len(result['failed']),1)
        self.assertEqual(path.read_bytes(),original)
        self.now += timedelta(hours=10)
        with patch('src.recommendations.stamp_file') as stamp:
            result = timestamp_pending(self.data,self.records,clock=self.clock)
            stamp.assert_not_called()
        self.assertEqual(len(result['failed']),1)
        self.assertEqual(path.read_bytes(),original)

    def test_stale_gap_and_cross_year_do_not_publish(self):
        self.now += timedelta(days=1)
        self.assertEqual(self.freeze()['status'],'waiting_for_history')
        self.now -= timedelta(days=1)
        with self.assertRaises(ValueError):
            daily_freeze(self.data,self.records[:10]+self.records[11:],self.settings,clock=self.clock)
        with self.assertRaises(ValueError):
            archive_interactive(self.data,{'issue':'../../invalid'},self.records)
