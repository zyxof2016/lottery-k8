from math import comb
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.coverage_targets import CONFIDENCE, SIZES, TARGETS, coverage_target_report, uniform_tail


class CoverageTargetsTests(unittest.TestCase):
    def test_exact_small_probability_and_no_80_ball_recommendation(self):
        r = coverage_target_report()
        self.assertEqual(r['maximum_size'],70)
        self.assertNotIn(80,[o['size'] for o in r['options']])
        self.assertAlmostEqual(uniform_tail(40,15),0.00938619142791877)
        self.assertEqual(uniform_tail(40,20),comb(40,20)/comb(80,20))
        self.assertEqual(uniform_tail(80,20),1)
        self.assertEqual(uniform_tail(70,10),1)

    def test_minimum_cardinality_really_first_satisfying_size(self):
        r = coverage_target_report()
        for t in TARGETS:
            for p in CONFIDENCE:
                row = r['requirements'][str(t)][str(p)]
                n = row['minimum_size']
                if n is None:
                    self.assertLess(uniform_tail(70,t),p/100)
                    self.assertIsNone(row['available_size']); self.assertIsNone(row['available_cost'])
                else:
                    self.assertGreaterEqual(uniform_tail(n,t),p/100)
                    if n>1:self.assertLess(uniform_tail(n-1,t),p/100)
                    self.assertEqual(row['available_size'],next(k for k in SIZES if k>=n))
                    self.assertGreaterEqual(row['available_probability'],p/100)

    def test_fixed_cardinality_and_target_monotonicity(self):
        for n in range(1,81):
            for t in TARGETS:
                self.assertGreaterEqual(uniform_tail(n,t),0)
                self.assertLessEqual(uniform_tail(n,t),1)
                if n<80:self.assertLessEqual(uniform_tail(n,t),uniform_tail(n+1,t))
            self.assertTrue(all(uniform_tail(n,a)>=uniform_tail(n,b) for a,b in zip(TARGETS,TARGETS[1:])))

    def test_bet_lower_bound_capacity_and_complement_guarantee(self):
        for row in coverage_target_report()['options']:
            self.assertGreaterEqual(10*row['bets'],row['size'])
            self.assertLess(10*(row['bets']-1),row['size'])
            self.assertEqual(row['cost'],2*row['bets'])
            self.assertEqual(row['repeated_positions'],row['bets']*10-row['size'])
            self.assertEqual(row['guaranteed_minimum_hits'],max(0,row['size']-60))
            self.assertEqual(row['expected_hits'],row['size']/4)

    def test_bad_values_and_boolean_not_accepted(self):
        for n in (0,81,True,20.0):
            with self.assertRaises(ValueError):uniform_tail(n,15)
        for t in (0,21,True,15.0):
            with self.assertRaises(ValueError):uniform_tail(40,t)

    def test_impossible_target_within_cap_remains_unavailable(self):
        row=coverage_target_report()['requirements']['20']['80']
        self.assertFalse(row['attainable_within_70'])
        self.assertIsNone(row['minimum_size'])
        self.assertAlmostEqual(row['maximum_reference_probability_within_70'],.04579070078902784)

    def test_api_is_reference_and_does_not_generate_or_change_defaults(self):
        from unittest.mock import patch
        from src.web.review_api import router
        app=FastAPI();app.include_router(router)
        with patch('src.recommendations.forecast_next',side_effect=AssertionError('reference cannot generate')):
            r=TestClient(app).get('/api/recommendations/coverage-targets')
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['scope'],'uniform_reference_not_model_confidence')
        self.assertEqual(len(r.json()['options']),8)
