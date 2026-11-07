import copy
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.efficiency import efficiency_plans
from src.fetcher import save_to_csv,DrawRecord
from src.number_explanations import explain_numbers,EXPERTS
from src.recommendations import daily_freeze,issue_detail,review_tickets,settle_archives
from src.research.audit import read_checked
from src.research.engine import forecast_next
from src.research.pipeline import make_forecast
from test_research import sample_history,small_config
from test_pool_cover import client_fixture, legacy_pool_archive


class NumberExplanationTests(unittest.TestCase):
    def setUp(self):
        self.records=sample_history(40);self.config=small_config()
        self.forecast=forecast_next(self.records,'2020041',self.config)
        self.payload={'kind':'daily','forecast':self.forecast,'efficiency':efficiency_plans(self.forecast,self.config.seed,4),'presets':{}}

    def explain(self,name,draw=None,payload=None,tickets=None):
        payload=payload or self.payload
        if tickets is None:
            plan=payload['forecast']['variants'].get(name) or payload['efficiency'][name]
            tickets=plan['tickets']
        rows=review_tickets(tickets,draw)['tickets']
        return explain_numbers(payload,name,rows,draw)

    def test_all_80_scores_contributions_and_frozen_orders_for_every_model(self):
        for name,plan in self.forecast['variants'].items():
            explanation=self.explain(name)
            self.assertEqual(explanation['ranking'],plan['fusion_ranking'])
            self.assertEqual([r['number'] for r in explanation['ranked_numbers']],plan['fusion_ranking'])
            self.assertEqual([r['fusion_rank'] for r in explanation['ranked_numbers']],list(range(1,81)))
            self.assertTrue(explanation['construction_verified'],name)
            for row in explanation['ranked_numbers']:
                expected=sum(plan['weights'][i]*self.forecast['expert_scores'][e][row['number']-1] for i,e in enumerate(EXPERTS))
                self.assertAlmostEqual(row['fusion_score'],expected,places=12)
                self.assertAlmostEqual(sum(row['weighted_contributions'].values()),expected,places=12)
                self.assertEqual(row['selected'],row['ticket_exposure']>0)
                self.assertIn('实际',row['selection_reason'])

    def test_outcome_only_changes_labels_not_rank_scores_or_selection_reasons(self):
        before=self.explain('fusion_adaptive');after=self.explain('fusion_adaptive',range(1,21))
        for a,b in zip(before['ranked_numbers'],after['ranked_numbers']):
            for key in ('fusion_rank','fusion_score','weighted_contributions','selection_reason','construction_decisions'):
                self.assertEqual(a[key],b[key],key)
        self.assertEqual(sum(r['draw_hit'] for r in after['ranked_numbers']),20)

    def test_rescue_and_displaced_numbers_explain_the_actual_gate(self):
        for name in ('rescue_all','rescue_random'):
            e=self.explain(name);plan=self.forecast['variants'][name]
            rows={r['number']:r for r in e['ranked_numbers']}
            for n in plan['rescue']:
                self.assertIn('救援' if name=='rescue_random' else 'Top-K',rows[n]['gate_reason'])
                self.assertTrue(rows[n]['rescued'])
            for n in plan['removed_from_fusion']:
                self.assertIn('预留',rows[n]['selection_reason'])
                self.assertFalse(rows[n]['in_candidate_pool'])

    def test_uniform_reference_is_not_mislabeled_as_the_selection_algorithm(self):
        e=self.explain('efficiency:uniform:3')
        self.assertTrue(e['reference_only']);self.assertFalse(e['selector_uses_fusion'])
        self.assertEqual(e['ranking'],self.forecast['variants']['fusion_adaptive']['fusion_ranking'])
        self.assertTrue(all('均匀' in r['gate_reason'] for r in e['ranked_numbers']))
        e=self.explain('efficiency:compact')
        self.assertEqual(e['selection_kind'],'same_union');self.assertTrue(e['reference_only'])
        self.assertTrue(all('并集' in r['gate_reason'] for r in e['ranked_numbers']))

    def test_duplicate_fallback_is_audited_and_mismatch_does_not_get_a_false_reason(self):
        config=small_config(top_k=4,pick_n=2,tickets=3,rescue_slots=0,evidence_weight=1.)
        scores=np.tile(np.arange(80,0,-1)/80,(7,1));weights=np.full(7,1/7)
        forecast=make_forecast('2020041',scores,weights,config,None)
        p={'kind':'daily','forecast':forecast,'presets':{}}
        e=self.explain('fusion_adaptive',payload=p)
        self.assertTrue(e['construction_verified'])
        self.assertTrue(any(d['duplicate_fallback'] for r in e['ranked_numbers'] for d in r['construction_decisions']))
        tickets=copy.deepcopy(forecast['variants']['fusion_adaptive']['tickets']);tickets[-1]=[3,4]
        e=self.explain('fusion_adaptive',payload=p,tickets=tickets)
        self.assertFalse(e['construction_verified'])
        self.assertTrue(all('未能完整校验' in r['selection_reason'] for r in e['ranked_numbers']))

    def test_legacy_absent_weights_and_absent_forecast_are_not_invented(self):
        plan=self.payload['efficiency']['efficiency:pool:model:25']
        raw=self.forecast['expert_scores']
        p={'kind':'interactive','plan':{'tickets':plan['tickets'],'pool_metadata':{'basis':'model','ranking':plan['ranking']},
           'pool_evidence':[{'expert_scores':{e:raw[e][i] for e in EXPERTS}} for i in range(80)]}}
        rows=review_tickets(plan['tickets'])['tickets'];e=explain_numbers(p,'pool:model:25',rows)
        self.assertEqual(e['evidence_status'],'frozen_ranking_only')
        self.assertTrue(all(r['fusion_score'] is None and r['weighted_contributions'] is None for r in e['ranked_numbers']))
        e=explain_numbers(None,'old',rows)
        self.assertFalse(e['available']);self.assertIsNone(e['candidate_count'])
        self.assertTrue(all(r['fusion_rank'] is None and r['in_candidate_pool'] is None for r in e['ranked_numbers']))

    def test_old_frozen_files_and_review_are_preserved_when_enriched(self):
        now=datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);daily_freeze(root,self.records,{'research':self.config.to_dict(),'efficiency_version':4},clock=lambda:now)
            draw=DrawRecord('2020041',now.date(),frozenset(range(1,21)))
            save_to_csv(self.records+[draw],root/'kl8_history.csv');settle_archives(root,self.records+[draw],clock=lambda:now)
            files=list((root/'recommendations').rglob('*.json'));before={str(p):p.read_bytes() for p in files}
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no reforecast')):
                d=issue_detail(root,'2020041',strategy='fusion_adaptive')
            self.assertEqual(len(d['number_explanation']['ranked_numbers']),80)
            self.assertTrue(all('archived_reason_text' in r for r in d['detail']['numbers']))
            self.assertTrue(all(p.read_bytes()==before[str(p)] for p in files))

    def test_legacy_interactive_pool_freezes_weights_for_full_explanation(self):
        with client_fixture() as (client,root,records):
            p=legacy_pool_archive(root,records,'2020041')
            self.assertEqual(len(p['pool_metadata']['expert_weights']),7)
            d=issue_detail(root,'2020041','interactive:'+p['recommendation_archive']['archive_id'])
            e=d['number_explanation'];self.assertEqual(e['evidence_status'],'weighted_scores_and_frozen_ranking')
            self.assertTrue(all(r['fusion_score'] is not None for r in e['ranked_numbers']))

    def test_saved_tie_order_is_kept_and_invalid_evidence_fails_closed(self):
        scores=np.full((7,80),.5);forecast=make_forecast('2020041',scores,np.full(7,1/7),self.config,None)
        p={'kind':'daily','forecast':forecast,'presets':{}}
        e=self.explain('fusion_adaptive',payload=p)
        self.assertEqual(e['ranking'],forecast['variants']['fusion_adaptive']['fusion_ranking'])
        self.assertTrue(all(r['score_tie_count']==80 for r in e['ranked_numbers']))
        broken=copy.deepcopy(self.payload);broken['forecast']['variants']['fusion_adaptive']['weights'][0]=float('nan')
        with self.assertRaises(ValueError):self.explain('fusion_adaptive',payload=broken)
