import copy
import json
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src import native
from src.fetcher import DrawRecord, parse_draw_record, save_to_csv
from src.play_math import settle_tickets
from src.play_store import PlayRecord, save_play, load_play, settle_play_records
from src.play_store import PredictionStatus
from src.prizes import cache_official_prizes, fixed_table, floating_plays, load_official_prizes
from src.recommendations import archive_review, daily_freeze, issue_detail, review_tickets, settle_archives
from src.research.audit import read_checked, write_new
from test_research import sample_history, small_config


def fixture(issue='2026271'):
    return json.loads((Path(__file__).parent/'fixtures'/f'official-{issue}.json').read_text())


class PrizeRulesTests(unittest.TestCase):
    def test_mixed_rule_history_does_not_hide_the_old_nine_fixed_jackpot_tail(self):
        import numpy as np
        from src.research.statistics import inference
        config=small_config(pick_n=9,tickets=2,top_k=20,block_length=10)
        values=np.arange(200,dtype=float).reshape(-1,1)
        issues=['2025349']*100+['2025350']*100
        result=inference(values,['test/fixed_prize'],config,issues=issues)
        self.assertEqual(result['comparisons']['test/fixed_prize']['inference_status'],
                         'insufficient_material_prize_tail_events_descriptive_only')
        self.assertLess(result['expected_material_prize_tail_events'],20)
        self.assertEqual(result['prize_tail_rule_periods'],{'2025349':100,'2025350':100})

    def test_every_fixed_tier_matches_independent_official_responses(self):
        for issue in ('2025349','2026271'):
            raw=fixture(issue)
            official={g['type']:float(g['typemoney']) for g in raw['prizegrades'] if g['typemoney']!=''}
            for n,tiers in fixed_table(issue).items():
                for h,amount in tiers.items():
                    self.assertEqual(amount,official[f'x{n}z{h}'],(issue,n,h))
        self.assertEqual(floating_plays('2025349'),(10,))
        self.assertEqual(floating_plays('2025350'),(9,10))
        self.assertEqual(settle_tickets(9,set(range(1,21)),[list(range(1,10))],issue='2025349')['prize_fixed'],300000.)
        self.assertEqual(settle_tickets(9,set(range(1,21)),[list(range(1,10))],issue='2025350')['prize_fixed'],0.)

    def test_rust_and_reference_use_the_same_issue_table_all_tiers(self):
        self.assertTrue(native.available())
        self.assertTrue(hasattr(native._lib,'lk_settle_rules'))
        for issue in ('2025349','2025350'):
            for n in range(1,11):
                tickets=[list(range(81-n,81))]*8
                for h in range(n+1):
                    draw=set(tickets[0][:h])
                    actual=settle_tickets(n,draw,tickets,issue=issue)
                    with patch.object(native,'_lib',None):reference=settle_tickets(n,draw,tickets,issue=issue)
                    self.assertEqual(actual,reference,(issue,n,h))

    def test_cache_is_immutable_and_checks_official_draw_and_money(self):
        raw=fixture();draw=parse_draw_record(raw)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            first=cache_official_prizes(raw,root/'official_prizes')
            self.assertEqual(first,cache_official_prizes(raw,root/'official_prizes'))
            self.assertEqual(first,load_official_prizes(root,draw.issue,draw))
            changed=copy.deepcopy(raw);changed['prizegrades'][2]['typemoney']='721'
            with self.assertRaises(ValueError):cache_official_prizes(changed,root/'official_prizes')
            with self.assertRaises(ValueError):load_official_prizes(root,draw.issue,DrawRecord(draw.issue,draw.draw_date,frozenset(range(1,21))))
            for corrupt in ('nan','-1'):
                changed=copy.deepcopy(raw);changed['prizegrades'][2]['typemoney']=corrupt
                with self.assertRaises(ValueError):cache_official_prizes(changed,root/'other')
            changed=copy.deepcopy(raw);changed['prizegrades'].pop()
            with self.assertRaises(ValueError):cache_official_prizes(changed,root/'other')

    def test_nine_floating_prize_is_unknown_until_official_amount_is_available(self):
        raw=fixture();draw=parse_draw_record(raw);ticket=draw.sorted_numbers()[:9]
        pending=review_tickets([ticket],draw.numbers,issue=draw.issue)
        self.assertEqual(pending['summary']['fixed_prize'],0.)
        self.assertEqual(pending['summary']['floating_top_tickets'],1)
        self.assertIsNone(pending['summary']['total_prize'])
        self.assertIsNone(pending['summary']['break_even'])
        with tempfile.TemporaryDirectory() as tmp:
            official=cache_official_prizes(raw,Path(tmp))
            result=review_tickets([ticket],draw.numbers,issue=draw.issue,official=official)
            self.assertEqual(result['summary']['total_prize'],250000.)
            self.assertEqual(result['summary']['net_profit'],249998.)
            self.assertTrue(result['summary']['break_even'])
            self.assertEqual(result['tickets'][0]['result'],'floating_top')

    def test_winning_and_break_even_are_separate(self):
        tickets=[[1,2,21,22],[23,24,25,26],[27,28,29,30]]
        r=review_tickets(tickets,range(1,21),issue='2026271')['summary']
        self.assertEqual(r['prize_tickets'],1)
        self.assertEqual(r['fixed_prize'],3.)
        self.assertFalse(r['break_even'])
        self.assertEqual(r['net_profit'],-3.)
        self.assertEqual(r['roi'],-.5)

    def test_original_frozen_review_is_preserved_and_correction_is_auditable(self):
        records=sample_history(40);config=small_config()
        now=datetime(2020,2,10,2,tzinfo=timezone.utc);draw=DrawRecord('2020041',date(2020,2,10),frozenset(range(1,21)))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records+[draw],root/'kl8_history.csv')
            daily_freeze(root,records,{'research':config.to_dict()},clock=lambda:now)
            archive=root/'recommendations/daily/2020041.json';source=read_checked(archive)
            old=archive_review(source['payload'],draw,source['sha256']);old.pop('settlement_version')
            old['strategies']['fusion_adaptive']['summary']['fixed_prize']=999.
            path=root/'recommendations/reviews/2020041/2020041.json';prior=write_new(path,old)
            frozen=archive.read_bytes();original=path.read_bytes()
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no reforecast')):
                self.assertEqual(settle_archives(root,records+[draw],clock=lambda:now),1)
                self.assertEqual(settle_archives(root,records+[draw],clock=lambda:now),0)
                detail=issue_detail(root,draw.issue)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(archive.read_bytes(),frozen)
            self.assertEqual(detail['correction']['original_review_sha256'],prior['sha256'])
            self.assertTrue(detail['correction']['persisted'])
            self.assertNotEqual(detail['detail']['summary']['fixed_prize'],999.)
            corrected=root/'recommendations'/detail['correction']['file']
            self.assertEqual(read_checked(corrected)['payload']['supersedes_review_sha256'],prior['sha256'])

    def test_saved_plan_revisions_preserve_original_ticket_identity_and_results(self):
        raw=fixture();draw=parse_draw_record(raw);ticket=draw.sorted_numbers()[:4]
        record=PlayRecord('test','2026-10-12T02:00:00Z',draw.issue,4,'single_multi','fixed',886688,
                          'test','',1,2.,.001,1000.,tickets=[ticket],status=PredictionStatus.HIT,
                          prize_fixed=100.,draw_numbers=draw.sorted_numbers(),settled_at='old')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'plays.json';save_play([record],path)
            self.assertEqual(settle_play_records([draw],path),(1,0))
            updated=load_play(path)[0]
            self.assertEqual(updated.tickets,[ticket]);self.assertEqual(updated.prize_fixed,93.)
            self.assertEqual(updated.settlement_version,2)
            cache_official_prizes(raw,root/'official_prizes')
            self.assertEqual(settle_play_records([draw],path),(1,0))
            self.assertEqual(settle_play_records([draw],path),(0,0))
            with sqlite3.connect(path.with_suffix('.sqlite3')) as db:
                revisions=[json.loads(row[0]) for row in db.execute('SELECT payload FROM settlement_revisions')]
            self.assertEqual(len(revisions),2)
            self.assertEqual(revisions[0]['before']['prize_fixed'],100.)
            self.assertEqual(revisions[-1]['after']['prize_fixed'],93.)

    def test_objective_v2_adds_small_bets_without_changing_v1_predictions(self):
        from src.efficiency import efficiency_plans
        from src.research.engine import forecast_next
        from src.research.efficiency import evaluate
        records=sample_history(36);config=small_config()
        forecast=forecast_next(records[:30],records[30].issue,config)
        original=efficiency_plans(forecast,config.seed,1)
        new=efficiency_plans(forecast,config.seed,2)
        self.assertEqual(len(new),13)
        for name,plan in original.items():self.assertEqual(new[name]['tickets'],plan['tickets'])
        for b in (2,3,4,5):
            ts=new[f'efficiency:small_prize:{b}']['tickets']
            self.assertEqual(len(ts),b);self.assertTrue(all(len(t)==4 for t in ts))
            self.assertEqual(len({n for t in ts for n in t}),b*4)
        report=evaluate(records,config)
        self.assertEqual(len(report['strategies']),14)
        self.assertEqual(report['inference']['family_size'],50)
        self.assertEqual(report['settlement_version'],2)
