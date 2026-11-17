import gzip
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.cross_pool import (METHODS,SIZES,GuardedSelector,actual_pool_review,combination_rankings,
    empirical_frontier,forecast_pools,frequency_ranking,pool_families,threshold_pool,votes)
from src.fetcher import save_to_csv
from src.recommendations import daily_freeze,issue_detail,presets,review_tickets
from src.research.audit import read_checked,write_new
from src.research.engine import forecast_next
from src.research.cross_pool import evaluate
from test_pool_cover import client_fixture
from test_research import sample_history,small_config


def named_fixture():
    return {'single:a':[1,1,2,3],'single:b':[2,3,4],'fusion_adaptive':[1,2,3],
        'fusion_equal':[2,3,4],'weight_perturbed':[1,2,3],'duplicate':[3,2,1]}


class CrossPoolTests(unittest.TestCase):
    def test_source_content_deduplication_and_per_pool_vote_count(self):
        groups=pool_families(named_fixture())
        self.assertEqual(len(groups['all_schemes']),6);self.assertEqual(len(groups['distinct_schemes']),2)
        self.assertEqual(votes([[1,1,2],[2,3]])[1],1);self.assertEqual(votes([[1,1,2],[2,3]])[2],2)

    def test_strict_intersection_majority_union_and_empty_pool_do_not_fill_zero_vote_numbers(self):
        pools=[[1,2],[2,3],[2,4]]
        self.assertEqual(threshold_pool(pools,1),[2]);self.assertEqual(threshold_pool(pools,.5),[2])
        self.assertEqual(threshold_pool(pools,0),[1,2,3,4]);self.assertEqual(threshold_pool([[1],[2]],1),[])
        self.assertEqual(threshold_pool([[],[1]],1),[])

    def test_fixed_frequency_prefix_has_explicit_ties_and_zero_vote_fill(self):
        ranking=list(range(80,0,-1));pools=[[1,2,3],[2,3,4]]
        a=frequency_ranking(pools,ranking);b=frequency_ranking(pools,ranking,fusion_tie=True)
        self.assertEqual(a[:4],[2,3,1,4]);self.assertEqual(b[:4],[3,2,4,1])
        self.assertEqual(len(set(a[:40])),40);self.assertEqual(a[4],5);self.assertEqual(b[4],80)

    def test_rank_strata_are_outcome_free_nested_and_reproducible(self):
        a,_=combination_rankings(named_fixture(),list(range(1,81)),886688,'2026275')
        b,_=combination_rankings(named_fixture(),list(range(1,81)),886688,'2026275')
        self.assertEqual(a,b);self.assertEqual(set(a['stratified']),set(range(1,81)))
        self.assertEqual([sum((n-1)//20==i for n in a['stratified'][:10]) for i in range(4)],[3,3,2,2])

    def test_fixed_presets_and_all_61_sources_match_the_actual_frozen_template(self):
        config=small_config(pick_n=10,top_k=30,tickets=5);f=forecast_next(sample_history(40),'2020041',config)
        named=forecast_pools(f,config.seed);self.assertEqual(len(named),61)
        for name,plan in presets('2020041',config.seed,'fixed').items():
            self.assertEqual(set(named[name]),{n for t in plan['tickets'] for n in t})

    def test_causal_selector_fallback_training_gate_and_no_current_label_peeking(self):
        selector=GuardedSelector();base=np.asarray([[min(20,k//4) for k in SIZES] for method in METHODS],float)
        self.assertTrue(all(v=='fusion' for v in selector.choose('2020001')[0].values()))
        for i in range(120):
            row=base.copy();row[1]=np.minimum(20,row[1]+5+(i//20)%2)
            selector.observe(str(2020001+i),row)
        choices,meta=selector.choose('2020121');self.assertTrue(all(v=='experts_frequency' for v in choices.values()))
        self.assertEqual(meta['training_cutoff'],'2020120')
        selector.observe('2020121',base);next_choices,next_meta=selector.choose('2020122')
        self.assertEqual(choices,next_choices);self.assertEqual(next_meta['training_cutoff'],'2020120')
        with self.assertRaises(ValueError):selector.choose('2020121')
        with self.assertRaises(ValueError):selector.observe('2020122',np.zeros((2,2)))

    def test_empirical_frontier_keeps_size_coverage_tradeoffs_without_ranking_by_winnings(self):
        rows={'small':{'pool_size':20,'covered_winners':5},'bad':{'pool_size':30,'covered_winners':5},
              'middle':{'pool_size':30,'covered_winners':7},'large':{'pool_size':40,'covered_winners':10}}
        self.assertEqual(empirical_frontier(rows),['small','middle','large'])

    def test_full_grid_joint_correction_and_holdout_selection_use_development_only(self):
        records=sample_history(65);config=small_config(pick_n=10,top_k=30,tickets=5)
        with tempfile.TemporaryDirectory() as tmp:
            trace=Path(tmp)/'trace.gz';a=evaluate(records,config,trace)
            self.assertEqual(len(a['strategies']),110);self.assertEqual(a['joint_comparison_count'],210)
            self.assertEqual(a['source_pool_counts'],[61]);self.assertFalse(a['gate']['default_replacement_allowed'])
            self.assertIsNone(a['strategies']['experts:threshold:1']['mean']['pooled_precision'])
            split=30+int((len(records)-30)*.8)
            changed=records[:split]+[replace(r,numbers=frozenset(range(61,81))) for r in records[split:]]
            b=evaluate(changed,config)
            for k in SIZES:
                self.assertEqual(a['development_selected'][str(k)]['name'],b['development_selected'][str(k)]['name'])
                self.assertLess(a['development_selected'][str(k)]['selected_using_through'],a['holdout_first_issue'])
            with gzip.open(trace,'rt') as handle:
                for line in handle:
                    row=json.loads(line);self.assertLess(row['data_cutoff'],row['issue'])
                    if row['selector']['training_cutoff']:self.assertLess(row['selector']['training_cutoff'],row['issue'])

    def test_actual_diagnostics_never_use_draw_labels_to_select_a_pool(self):
        named=named_fixture()
        # Normalize the deliberately duplicated raw source fixture before reviewing tickets.
        strategies={name:review_tickets([sorted(set(ns))]) for name,ns in named.items()}
        a=actual_pool_review(strategies,list(range(1,81)),886688,'2026274',range(1,21))
        b=actual_pool_review(strategies,list(range(1,81)),886688,'2026274',range(61,81))
        self.assertEqual([s['pool_numbers'] for s in a['strategies']],[s['pool_numbers'] for s in b['strategies']])
        self.assertEqual([row['ranking'] for row in a['rankings']],[row['ranking'] for row in b['rankings']])
        self.assertEqual([row['method'] for row in a['rankings']],list(METHODS))
        self.assertTrue(all(set(row['ranking'])==set(range(1,81)) and len(row['ranking'])==80 for row in a['rankings']))
        self.assertEqual(a['rankings'][0]['ranking'],list(range(1,81)))
        self.assertNotEqual(a['rankings'][0]['winning_ranks'],b['rankings'][0]['winning_ranks'])
        self.assertFalse(a['actual_recommendation']);self.assertEqual(a['source_pool_count'],6)
        self.assertEqual(actual_pool_review({'one':review_tickets([[1,2,3]])},list(range(1,81)),1,'2026274'),None)

    def test_pending_diagnostics_keep_hits_unknown(self):
        strategies={name:review_tickets([sorted(set(ns))]) for name,ns in named_fixture().items()}
        result=actual_pool_review(strategies,list(range(1,81)),886688,'2026275')
        self.assertTrue(all(s['covered_winner_count'] is None and s['uncovered_winners'] is None for s in result['strategies']))
        self.assertEqual(len(result['rankings']),len(METHODS))
        self.assertTrue(all('winning_ranks' not in row and 'need' not in row for row in result['rankings']))

    def test_public_report_validates_digest_and_download_allowlist(self):
        with client_fixture() as (client,root,records),patch('src.web.review_api.DATA_ROOT',root):
            self.assertFalse(client.get('/api/recommendations/cross-pool').json()['available'])
            path=root/'cross_pool/report-v1.json';write_new(path,{'periods':1})
            self.assertTrue(client.get('/api/recommendations/cross-pool').json()['available'])
            self.assertEqual(client.get('/api/recommendations/cross-pool/files/report-v1.json').status_code,200)
            self.assertEqual(client.get('/api/recommendations/cross-pool/files/auth.json').status_code,404)
            value=json.loads(path.read_text());value['payload']['periods']=2;path.write_text(json.dumps(value))
            self.assertEqual(client.get('/api/recommendations/cross-pool').status_code,409)

    def test_daily_archive_counts_and_bytes_preserved_when_deriving_cross_pool_rows(self):
        records=sample_history(40);config=small_config(pick_n=10,top_k=30,tickets=5)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records,root/'kl8_history.csv')
            daily_freeze(root,records,{'research':config.to_dict(),'efficiency_version':4},clock=lambda:datetime(2020,2,10,2,tzinfo=timezone.utc))
            path=root/'recommendations/daily/2020041.json';before=path.read_bytes()
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no retrospective prediction')):d=issue_detail(root,'2020041')
            self.assertEqual(len(d['strategies']),62);self.assertEqual(d['cross_pool']['source_pool_count'],62)
            self.assertFalse(d['cross_pool']['actual_recommendation']);self.assertEqual(before,path.read_bytes())
