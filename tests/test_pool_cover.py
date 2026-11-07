import gzip
import json
import math
import tempfile
import unittest
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.efficiency import efficiency_plans
from src.fetcher import save_to_csv
from src.pool_cover import POOL_SIZES, pool_orders, pool_plan, review_pool, uniform_pool_reference
from src.recommendations import daily_freeze, issue_detail
from src.research.audit import history_digest, read_checked, write_new
from src.research.engine import forecast_next
from src.research.pool_coverage import evaluate
from test_research import sample_history, small_config


@contextmanager
def client_fixture():
    from src.web.app import app
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root=Path(tmp);records=sample_history(40);save_to_csv(records,root/'kl8_history.csv')
        (root/'config.json').write_text('{"master_seed":886688}')
        (root/'recommendations.json').write_text(json.dumps({'research':small_config().to_dict()}))
        for key,value in [('src.web.api.DEFAULT_DATA_PATH',root/'kl8_history.csv'),
                          ('src.web.api.DEFAULT_CONFIG_PATH',root/'config.json'),
                          ('src.web.api.DEFAULT_PLAY_STORE',root/'plays.json')]:
            stack.enter_context(patch(key,value))
        client=stack.enter_context(TestClient(app,raise_server_exceptions=False))
        yield client,root,records


def legacy_pool_archive(root, records, issue, mode='pool_cover', pool_size=25, coverage_goal='expand', bets=4):
    """Archive a plan in the format the retired pool_cover/coverage_budget generator wrote."""
    from src.play_math import BET_COST, single_multi_top_prize_prob
    from src.recommendations import archive_interactive
    from src.research.config import ResearchConfig
    from src.research.pipeline import number_evidence
    from src.research.scoring import EXPERTS
    settings=json.loads((root/'recommendations.json').read_text())
    config=ResearchConfig(**{**settings.get('research',{}),'seed':886688})
    past=[r for r in records if r.issue<issue]
    forecast=forecast_next(past,issue,config)
    if mode=='coverage_budget':
        from src.coverage_budget import coverage_plan
        selected=coverage_plan(forecast,coverage_goal,bets)
    else:
        selected=pool_plan(forecast,config.seed,pool_size,'model')
    tickets=selected['tickets'];p_top=single_multi_top_prize_prob(10,len(tickets),tickets)
    evidence=number_evidence(forecast,'fusion_adaptive')
    for row in evidence:
        included=row['number'] in selected['pool_numbers']
        row.update(reason='ticketed' if included else 'below_candidate_cutoff',in_candidate_pool=included,in_core=included,rescued=False)
    plan={'pick_n':10,'mode':'single_multi','issue':issue,'number_mode':'per_issue','bet_count':len(tickets),
        'cost':len(tickets)*BET_COST,'tickets':tickets,'top_prize_prob':p_top,'top_prize_odds':1/p_top,
        'strategy_name':f"coverage:{coverage_goal}:{len(tickets)}" if mode=='coverage_budget' else f"pool:model:{selected['pool_size']}",
        'rationale':selected['rationale'],'compound_numbers':[],'bankers':[],'drags':[],'master_seed':886688,
        'pool_metadata':{'ranking':selected['ranking'],'basis':'model',
            'expert_weights':dict(zip(EXPERTS,forecast['variants']['fusion_adaptive']['weights'])),
            'data_cutoff':forecast['data_cutoff'],'seed':config.seed,'history_sha256':history_digest(past),
            'history_count':len(past),'config':config.to_dict(),'weight_training_cutoff':forecast['weight_training_cutoff'],
            'score_kind':'rank_evidence_not_probability',
            'objective':'coverage_efficiency' if mode=='coverage_budget' else 'compact_pool_draw_recall',
            **({'baseline_tickets':selected['baseline_tickets'],'original_union':selected['original_union'],
                'selection_order':selected['selection_order'],'coverage_goal':coverage_goal} if mode=='coverage_budget' else {})},
        'pool_evidence':evidence,'pool_review':review_pool(selected['pool_numbers'],ranking=selected['ranking'])}
    if mode=='coverage_budget':
        plan['coverage_comparison']={**selected['coverage_comparison'],'basis':'same_generation_history_only_baseline'}
    plan['recommendation_archive']=archive_interactive(root,plan,records)
    return plan


class PoolCoverTests(unittest.TestCase):
    def test_uniform_reference_uses_exact_finite_population_probabilities(self):
        for size in range(1,81):
            r=uniform_pool_reference(size)
            self.assertEqual(r['expected_covered_winners'],size/4)
            self.assertEqual(r['full_cover_probability'],math.comb(size,20)/math.comb(80,20) if size>=20 else 0.)
            self.assertGreaterEqual(r['targets']['10'],r['targets']['15'])
            self.assertGreaterEqual(r['targets']['15'],r['targets']['18'])
            self.assertGreaterEqual(r['targets']['18'],r['targets']['20'])
        self.assertEqual(uniform_pool_reference(79)['full_cover_probability'],.75)
        self.assertEqual(uniform_pool_reference(80)['full_cover_probability'],1.)
        self.assertLess(uniform_pool_reference(30)['full_cover_probability'],1e-10)

    def test_nested_pools_have_fewest_bets_and_v4_preserves_all_v3_tickets(self):
        records=sample_history(40);config=small_config()
        forecast=forecast_next(records,'2020041',config)
        for basis in ('model','uniform'):
            previous=set()
            for size in POOL_SIZES:
                plan=pool_plan(forecast,config.seed,size,basis)
                union={n for t in plan['tickets'] for n in t}
                self.assertEqual(len(union),size)
                self.assertEqual(union,set(plan['ranking'][:size]))
                self.assertEqual(len(plan['tickets']),math.ceil(size/10))
                self.assertLess(size,80);self.assertTrue(previous<=union);previous=union
        new=efficiency_plans(forecast,config.seed,4)
        self.assertEqual(len(new),23)
        for name,old in efficiency_plans(forecast,config.seed,3).items():
            self.assertEqual(new[name]['tickets'],old['tickets'])
        for size in (19,21,80,True):
            with self.assertRaises(ValueError):pool_plan(forecast,config.seed,size)

    def test_prefix_minimum_is_hindsight_only_and_cannot_expand_issued_pool(self):
        ranking=list(range(80,0,-1));pool=ranking[:25];original=list(pool)
        r=review_pool(pool,range(1,21),ranking)
        self.assertEqual(r['covered_winner_count'],0);self.assertEqual(r['missed_count'],20)
        self.assertFalse(r['full_cover']);self.assertEqual(r['minimum_prefix_for_targets']['20'],80)
        self.assertEqual(pool,original)
        self.assertIsNone(review_pool(pool,ranking=ranking)['minimum_prefix_for_targets'])
        self.assertIsNone(review_pool(list(range(1,26)),range(1,21),ranking)['minimum_prefix_for_targets'])
        r=review_pool(list(range(1,26)),range(1,21),list(range(1,81)))
        self.assertTrue(r['full_cover']);self.assertEqual(r['minimum_prefix_for_targets']['20'],20)

    def test_rolling_trace_and_random_baselines_are_reproducible_without_future_data(self):
        records=sample_history(36);config=small_config(bootstrap_repeats=199)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl.gz';report=evaluate(records,config,path)
            rows=[json.loads(line) for line in gzip.open(path,'rt')]
        self.assertEqual(report['periods'],6);self.assertEqual(report['inference']['family_size'],120)
        self.assertEqual(len(report['strategies']),16)
        expected=pool_orders(forecast_next(records[:30],records[30].issue,config),config.seed)
        self.assertEqual(rows[0]['rankings'],expected)
        altered=records[:30]+[type(r)(r.issue,r.draw_date,frozenset(range(61,81))) for r in records[30:]]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.gz';evaluate(altered,config,path)
            first=json.loads(next(iter(gzip.open(path,'rt'))))
        self.assertEqual(first['rankings'],rows[0]['rankings'])
        for row in rows:
            self.assertLess(row['data_cutoff'],row['issue'])
        self.assertIsNone(report['inference']['comparisons']['model_minus_uniform:20/at_least_20_lift']['ci95'])

    def test_future_daily_freeze_has_62_strategies_and_cannot_rewrite_old_archive(self):
        records=sample_history(40);config=small_config();now=datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records,root/'kl8_history.csv')
            result=daily_freeze(root,records,{'research':config.to_dict(),'efficiency_version':4},clock=lambda:now)
            self.assertEqual(result['strategies'],62)
            path=root/'recommendations/daily/2020041.json';original=path.read_bytes()
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no reforecast')):
                r=issue_detail(root,'2020041',strategy='efficiency:pool:model:25')
                self.assertEqual(r['pool_review']['pool_size'],25)
                self.assertIsNone(r['pool_review']['full_cover'])
                self.assertEqual(len(r['detail']['numbers']),80)
                self.assertEqual([row['size'] for row in r['budget_curve']['rows']],[20,25,30,35,40,50,60,70])
                self.assertEqual(len(r['budget_curve']['steps']),7)
                self.assertTrue(all(row['covered_winner_count'] is None for row in r['budget_curve']['rows']))
                self.assertEqual(daily_freeze(root,records,{'efficiency_version':3},clock=lambda:now)['status'],'already_frozen')
            self.assertEqual(path.read_bytes(),original)

    def test_legacy_interactive_pool_archive_keeps_evidence_and_historical_cutoff(self):
        with client_fixture() as (client,root,records):
            plan=legacy_pool_archive(root,records,'2020041')
            self.assertEqual(plan['bet_count'],3);self.assertEqual(len(plan['pool_evidence']),80)
            path=next((root/'recommendations/interactive/2020041').glob('*.json'))
            frozen=path.read_bytes();detail=issue_detail(root,'2020041','interactive:'+path.stem)
            self.assertEqual(detail['pool_review']['pool_size'],25)
            self.assertTrue(all(row.get('expert_scores') for row in detail['detail']['numbers']))
            self.assertEqual(path.read_bytes(),frozen)
            historical=legacy_pool_archive(root,records,'2020035')
            self.assertEqual(historical['pool_metadata']['history_count'],34)
            self.assertTrue(historical['recommendation_archive']['known_outcome_at_generation'])
            archive=next((root/'recommendations/interactive/2020035').glob('*.json'))
            payload=read_checked(archive)['payload']
            self.assertEqual(payload['data_cutoff'],'2020034')
            self.assertEqual(payload['input_history_sha256'],history_digest(records[:34]))
            self.assertEqual(payload['cache_history_sha256'],history_digest(records))
            frozen=archive.read_bytes()
            with patch('src.web.review_api.DATA_ROOT',root):
                historical_detail=client.get('/api/recommendations/issues/2020035?archive=interactive:'+archive.stem)
            self.assertEqual(historical_detail.status_code,200,historical_detail.text)
            self.assertTrue(historical_detail.json()['provenance']['known_outcome_at_generation'])
            from src.recommendations import settle_archives
            self.assertGreaterEqual(settle_archives(root,records),1)
            self.assertEqual(archive.read_bytes(),frozen)

    def test_generator_rejects_retired_structure_modes(self):
        with client_fixture() as (client,root,records):
            for body in ({'mode':'pool_cover','pool_size':30},{'mode':'coverage_budget','bets':4},
                         {'mode':'optimized','plan_type':'jackpot_balanced_11'}):
                response=client.post('/api/plans/generate',json={'pick_n':10,'number_mode':'per_issue','issue':'2020041',**body})
                self.assertEqual(response.status_code,400,body)
            self.assertFalse((root/'recommendations/interactive').exists())

    def test_pool_report_endpoint_checks_integrity(self):
        from src.web.review_api import router
        app=FastAPI();app.include_router(router)
        with tempfile.TemporaryDirectory() as tmp,patch('src.web.review_api.DATA_ROOT',Path(tmp)):
            client=TestClient(app);self.assertFalse(client.get('/api/recommendations/pool-coverage').json()['available'])
            path=Path(tmp)/'pool_coverage/report-v1.json';write_new(path,{'periods':6})
            self.assertEqual(client.get('/api/recommendations/pool-coverage').json()['payload']['periods'],6)
            path.write_text(path.read_text().replace('"periods":6','"periods":7'))
            self.assertEqual(client.get('/api/recommendations/pool-coverage').status_code,409)
