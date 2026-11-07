import copy
import json
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

from src.coverage_budget import compare_coverage,coverage_plan,issued_coverage_options
from src.fetcher import save_to_csv
from src.number_explanations import explain_numbers,EXPERTS
from src.pool_cover import review_pool
from src.recommendations import daily_freeze,issue_detail,review_tickets
from test_pool_cover import client_fixture, legacy_pool_archive
from test_research import sample_history,small_config


def forecast_fixture(nonprefix=False):
    tickets=[list(range(1,11)),list(range(11,21)),list(range(21,31)),list(range(1,11)),list(range(11,21))]
    if nonprefix:tickets=[list(range(1,10))+[n] for n in range(76,81)]
    return {'issue':'2020041','variants':{'fusion_adaptive':{'fusion_ranking':list(range(1,81)),'tickets':tickets}}}


class CoverageBudgetTests(unittest.TestCase):
    def test_preserve_minimum_and_expand_four_bets_retain_every_original_number(self):
        f=forecast_fixture();preserve=coverage_plan(f,'preserve',4);expand=coverage_plan(f,'expand',4)
        self.assertEqual(len(preserve['tickets']),3)
        self.assertEqual(preserve['coverage_comparison']['saved_cost'],4)
        self.assertTrue(preserve['coverage_comparison']['same_union'])
        self.assertEqual(expand['coverage_comparison']['proposed_coverage'],40)
        self.assertEqual(expand['coverage_comparison']['added_numbers'],list(range(31,41)))
        self.assertTrue(expand['coverage_comparison']['fewer_bets_and_more_numbers'])
        self.assertEqual(expand['coverage_comparison']['new_repeated_positions'],0)
        a=compare_coverage(f['variants']['fusion_adaptive']['tickets'],expand['tickets'],range(1,21))
        b=compare_coverage(f['variants']['fusion_adaptive']['tickets'],expand['tickets'],range(21,41))
        self.assertEqual(a['covered_winner_delta'],0) # Extra balls may all miss.
        self.assertEqual(b['covered_winner_delta'],10)

    def test_equal_union_sizes_are_not_a_no_loss_guarantee(self):
        old=[list(range(i,i+10)) for i in (1,11,21)]
        new=[list(range(i,i+10)) for i in (31,41,51)]
        c=compare_coverage(old,new,range(1,21))
        self.assertEqual(c['original_coverage'],c['proposed_coverage'])
        self.assertFalse(c['no_lower_unique_hits_for_any_draw'])
        self.assertEqual(c['covered_winner_delta'],-20)

    def test_nonprefix_original_union_is_preserved_before_rank_based_additions(self):
        f=forecast_fixture(True);p=coverage_plan(f,'preserve',3);e=coverage_plan(f,'expand',4)
        union={n for t in f['variants']['fusion_adaptive']['tickets'] for n in t}
        self.assertEqual(len(p['tickets']),2);self.assertEqual(set(p['pool_numbers']),union)
        self.assertEqual(p['coverage_comparison']['new_repeated_positions'],6)
        self.assertTrue(union<=set(e['pool_numbers']));self.assertIn(80,e['pool_numbers'])
        self.assertEqual(len(set(e['pool_numbers'])),40)
        self.assertIsNone(review_pool(e['pool_numbers'],range(1,21),e['ranking'])['minimum_prefix_for_targets'])

    def test_budget_cannot_silently_discard_original_numbers(self):
        for goal in ('preserve','expand'):
            with self.assertRaises(ValueError):coverage_plan(forecast_fixture(),goal,2)
        for bets in (0,8,True):
            with self.assertRaises(ValueError):coverage_plan(forecast_fixture(),'expand',bets)
        with self.assertRaises(ValueError):coverage_plan(forecast_fixture(),'unknown',4)
        f=forecast_fixture();f['variants']['fusion_adaptive']['tickets']=[list(range(i,i+10)) for i in range(1,81,10)]
        with self.assertRaises(ValueError):coverage_plan(f,'preserve',7)

    def test_issued_options_ignore_draw_results_and_remove_dominated_coverage(self):
        f=forecast_fixture();old=f['variants']['fusion_adaptive']['tickets']
        t3=coverage_plan(f,'preserve',4)['tickets'];t4=coverage_plan(f,'expand',4)['tickets']
        # This two-bet uniform plan wins all 20 in one test draw but drops the original union.
        uniform=[list(range(61,71)),list(range(71,81))]
        t35=[list(range(i,i+10)) for i in (1,11,21)]+list([list(range(26,36))])
        plans={'fusion_adaptive':old,'compact':t3,'expanded':t4,'dominated35':t35,'lucky_uniform':uniform}
        a={n:review_tickets(t,range(1,21)) for n,t in plans.items()}
        b={n:review_tickets(t,range(61,81)) for n,t in plans.items()}
        ea=issued_coverage_options(a,range(1,21));eb=issued_coverage_options(b,range(61,81))
        self.assertEqual([r['name'] for r in ea['options']],['compact','expanded'])
        self.assertEqual([r['name'] for r in eb['options']],['compact','expanded'])
        self.assertTrue(ea['actual_recommendations_only'])

    def test_new_selection_explanation_does_not_confuse_priority_order_with_fusion_rank(self):
        p=coverage_plan(forecast_fixture(True),'expand',4)
        meta={'objective':'coverage_efficiency','basis':'model','ranking':p['ranking'],
              'selection_order':p['selection_order'],'original_union':p['original_union'],
              'expert_weights':dict.fromkeys(EXPERTS,1/7)}
        payload={'kind':'interactive','plan':{'pool_metadata':meta,
                 'pool_evidence':[{'expert_scores':dict.fromkeys(EXPERTS,.5)} for i in range(80)]}}
        e=explain_numbers(payload,'coverage:expand:4',review_tickets(p['tickets'])['tickets'])
        row=next(r for r in e['ranked_numbers'] if r['number']==80)
        self.assertEqual(row['fusion_rank'],80)
        self.assertTrue(row['selected']);self.assertIn('优先全部保留',row['selection_reason'])
        self.assertTrue(e['selector_uses_fusion'])

    def test_legacy_coverage_archive_keeps_frozen_baseline_comparison(self):
        with client_fixture() as (client,root,records):
            config=small_config(pick_n=10,top_k=30,tickets=5)
            (root/'recommendations.json').write_text(json.dumps({'research':config.to_dict()}))
            p=legacy_pool_archive(root,records,'2020041',mode='coverage_budget');c=p['coverage_comparison']
            self.assertEqual(p['cost'],8);self.assertEqual(c['original_bets'],5)
            self.assertEqual(c['original_coverage'],30);self.assertEqual(c['proposed_coverage'],40)
            self.assertEqual(c['dropped_numbers'],[])
            d=issue_detail(root,'2020041','interactive:'+p['recommendation_archive']['archive_id'])
            self.assertTrue(d['coverage_comparison']['no_lower_unique_hits_for_any_draw'])
            self.assertEqual(d['number_explanation']['selection_kind'],'coverage')
            historic=legacy_pool_archive(root,records,'2020035',mode='coverage_budget')
            self.assertEqual(historic['pool_metadata']['data_cutoff'],'2020034')
            preserved=legacy_pool_archive(root,records,'2020041',mode='coverage_budget',coverage_goal='preserve',bets=7)
            self.assertEqual(preserved['bet_count'],3)

    def test_default_prefers_issued_four_bet_coverage_without_modifying_old_freeze(self):
        records=sample_history(40);config=small_config(pick_n=10,top_k=30,tickets=5)
        now=datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records,root/'kl8_history.csv')
            daily_freeze(root,records,{'research':config.to_dict(),'efficiency_version':4},clock=lambda:now)
            path=root/'recommendations/daily/2020041.json';before=path.read_bytes()
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no reforecast on read')):
                d=issue_detail(root,'2020041')
            self.assertEqual(d['strategy'],'efficiency:model:4')
            self.assertTrue(d['coverage_comparison']['fewer_bets_and_more_numbers'])
            self.assertEqual(path.read_bytes(),before)
