import copy
import gzip
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.number_predictor import NumberPredictor, POLICY, constrained_probabilities
from src.research.number_accuracy import (MODELS, candidate_forecasts, comparison_keys,
    evaluate, number_candidates_next)
from test_research import sample_history, small_config


class NumberPredictorTests(unittest.TestCase):
    def test_planted_stable_number_bias_is_learned_without_future_label(self):
        model = NumberPredictor()
        for i in range(150):
            model.observe(str(2020001+i), range(1, 21))
        result = model.predict('2020151', refit=True)
        self.assertLess(result['training_cutoff'], result['issue'])
        for item in result['models'].values():
            self.assertEqual(set(item['ranking'][:20]), set(range(1,21)))
            p = np.asarray(item['probabilities'])
            self.assertAlmostEqual(float(p.sum()),20,places=9)
            self.assertTrue(((p>0)&(p<1)).all())
            self.assertLess(np.mean((p-np.r_[np.ones(20),np.zeros(60)])**2),.1875)

    def test_transition_learns_planted_alternation_beyond_static_frequency(self):
        model = NumberPredictor()
        for i in range(150):
            model.observe(str(2020001+i), range(1,21) if i%2 == 0 else range(21,41))
        result = model.predict('2020151',refit=True)
        transition = result['models']['transition_ridge']
        self.assertEqual(set(transition['ranking'][:20]),set(range(1,21)))
        y = np.r_[np.ones(20),np.zeros(60)]
        self.assertLess(np.mean((np.asarray(transition['probabilities'])-y)**2),
                        np.mean((np.asarray(result['models']['marginal_eb']['probabilities'])-y)**2))

    def test_history_is_bounded_and_invalid_observations_cannot_mutate_state(self):
        model = NumberPredictor()
        for r in sample_history(400):
            model.observe(r.issue,r.numbers)
        self.assertEqual(len(model.draws),365)
        self.assertEqual(len(model.training),365)
        self.assertEqual(model.periods,400)
        before=copy.deepcopy(model.__dict__)
        for issue,numbers in (('2020400',range(1,21)),('2020401',[1]*20),('bad',range(1,21))):
            with self.assertRaises(ValueError):model.observe(issue,numbers)
        self.assertEqual(model.periods,before['periods'])
        np.testing.assert_array_equal(model.counts,before['counts'])
        with self.assertRaises(ValueError):model.predict(model.last_issue)

    def test_intercept_constraint_and_input_validation(self):
        for values in (np.zeros(80),np.linspace(-30,30,80),np.repeat([10.,-10.],40)):
            p=constrained_probabilities(values)
            self.assertAlmostEqual(float(p.sum()),20,places=8)
            self.assertTrue(np.isfinite(p).all())
        for values in (np.zeros(79),np.full(80,np.nan)):
            with self.assertRaises(ValueError):constrained_probabilities(values)


class NumberAccuracyTests(unittest.TestCase):
    def test_current_and_future_outcomes_cannot_change_prediction(self):
        records=sample_history(95);config=small_config(warmup=60,refit_interval=20)
        reference=next(candidate_forecasts(records,config))
        changed=list(records)
        changed[60:]=[replace(r,numbers=frozenset(range(61,81))) for r in records[60:]]
        self.assertEqual(reference,next(candidate_forecasts(changed,config)))

    def test_next_prediction_matches_rolling_at_and_between_refits(self):
        records=sample_history(95);config=small_config(warmup=60,refit_interval=20)
        reference={f['history_count']:c for f,c in candidate_forecasts(records,config)}
        for n in (60,61,79,80,94):
            actual=number_candidates_next(records[:n],records[n].issue,config)
            self.assertEqual(actual,reference[n])
        for model in MODELS:
            self.assertEqual(reference[61]['training_cutoff'],reference[60]['training_cutoff'])

    def test_report_controls_joint_family_cost_and_current_label_timing(self):
        records=sample_history(105);config=small_config(warmup=60,refit_interval=20)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.gz'
            report=evaluate(records,config,path)
            trace=[json.loads(s) for s in gzip.open(path,'rt')]
        self.assertEqual(report['periods'],45)
        self.assertEqual(report['joint_comparison_count'],2*len(comparison_keys()))
        self.assertFalse(report['default_replacement_allowed'])
        self.assertEqual(report['inference_config']['pick_n'],10)
        self.assertEqual(report['inference_config']['tickets'],4)
        for row in trace:
            self.assertLess(row['candidate']['data_cutoff'],row['issue'])
            for tickets in row['tickets'].values():
                self.assertEqual(len(tickets),4)
                self.assertEqual(len({n for t in tickets for n in t}),40)
        for stage in ('inference','final_segment_inference'):
            for key,item in report[stage]['comparisons'].items():
                if key.endswith('/fixed_prize'):
                    self.assertIsNone(item['p_holm_joint'])
                    self.assertIsNone(item['ci95'])
        self.assertEqual(report['strategies']['uniform']['mean']['brier'],.1875)
        self.assertTrue(all(not g['default_replacement_allowed'] for g in report['gates'].values()))

    def test_minimum_history_and_invalid_target_rejected(self):
        records=sample_history(40);config=small_config(warmup=30)
        with self.assertRaises(ValueError):number_candidates_next(records[:20],'2020041',config)
        with self.assertRaises(ValueError):number_candidates_next(records,'2020040',config)


if __name__ == '__main__':unittest.main()
