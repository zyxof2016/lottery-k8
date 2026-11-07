import unittest
from src.complementarity import complementary_order


class ComplementarityTests(unittest.TestCase):
    def setUp(self):
        self.rank = list(range(1,81))
        self.pools = {'fusion_adaptive':self.rank[:30],
                      **{f'single:{i}':self.rank[i*7:i*7+30] for i in range(7)}}

    def test_exact_size_preserves_original_and_dictionary_order_is_irrelevant(self):
        for method in ('balanced','round_robin'):
            for k in (30,40,50,60,70):
                r=complementary_order(self.pools,self.rank,30,method,k)
                self.assertEqual(len(r),len(set(r)));self.assertEqual(len(r),k)
                self.assertTrue(set(self.pools['fusion_adaptive'])<=set(r))
                self.assertEqual(r,complementary_order(dict(reversed(list(self.pools.items()))),self.rank,30,method,k))

    def test_exhausted_expert_union_fills_in_frozen_rank_order(self):
        pools={'fusion_adaptive':self.rank[:30],**{f'single:{i}':self.rank[:30] for i in range(7)}}
        for method in ('balanced','round_robin'):
            self.assertEqual(complementary_order(pools,self.rank,30,method,50),self.rank[:50])

    def test_core20_and_zero_are_distinct_fixed_experiments(self):
        for core in (0,20):
            r=complementary_order(self.pools,self.rank,core,'balanced',40)
            self.assertEqual(len(set(r)),40)
            self.assertEqual(r[:core],self.rank[:core])
        self.assertNotEqual(complementary_order(self.pools,self.rank,0),complementary_order(self.pools,self.rank,30))

    def test_bad_evidence_rejected_and_no_outcome_parameter(self):
        import inspect
        self.assertNotIn('draw',inspect.signature(complementary_order).parameters)
        for rank in ([1]*80,list(range(80)),[True,*range(2,81)]):
            with self.assertRaises(ValueError):complementary_order(self.pools,rank)
        for core,limit in ((True,40),(30,20),(10,40),(30,80)):
            with self.assertRaises(ValueError):complementary_order(self.pools,self.rank,core,limit=limit)
        with self.assertRaises(ValueError):complementary_order({'fusion_adaptive':self.rank[:30]},self.rank)

    def test_published_exploration_matches_source_and_has_no_qualified_size(self):
        from pathlib import Path
        import hashlib
        from src.research.audit import read_checked
        root=Path(__file__).resolve().parents[1]
        report=read_checked(root/'src/web/static/research/complementarity-v1.json')['payload']
        self.assertEqual(report['periods'],1995);self.assertEqual(report['joint_comparisons'],30)
        self.assertEqual(report['holdout_periods'],399)
        self.assertEqual(report['historically_qualified_sizes'],[])
        self.assertFalse(report['default_replacement_allowed'])
        self.assertEqual(report['selector_source_sha256'],hashlib.sha256((root/'src/complementarity.py').read_bytes()).hexdigest())

    def test_report_api_rejects_tampered_artifact(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.research.audit import write_new
        from src.web.review_api import router
        app=FastAPI();app.include_router(router);client=TestClient(app)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'report.json'
            with patch('src.web.review_api.COMPLEMENTARITY_REPORT',p):
                self.assertFalse(client.get('/api/recommendations/complementarity').json()['available'])
                write_new(p,{'periods':1995})
                self.assertEqual(client.get('/api/recommendations/complementarity').status_code,200)
                e=json.loads(p.read_text());e['payload']['periods']=1996;p.write_text(json.dumps(e))
                self.assertEqual(client.get('/api/recommendations/complementarity').status_code,409)
