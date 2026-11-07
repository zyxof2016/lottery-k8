import gzip
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.fetcher import save_to_csv
from src.rank_focus import POLICY, RidgeRanker, rank_diagnostics, rolling_rank_forecasts
from src.recommendations import daily_freeze, issue_detail
from src.research.audit import write_new
from src.research.engine import rolling_forecasts
from src.research.rank_focus import evaluate
from test_pool_cover import client_fixture
from test_research import sample_history, small_config


def signal():
    scores=np.full((7,80),.5);scores[0]=np.r_[np.ones(20),np.zeros(60)];scores[1]=1-scores[0]
    return scores


class RankFocusTests(unittest.TestCase):
    def test_signed_regularization_learns_opposing_collinear_scores_without_singular_fit(self):
        model=RidgeRanker(small_config(weight_window=40))
        for i in range(30):model.observe(str(2020001+i),signal(),range(1,21))
        p=model.predict('2020031',signal(),'2020030')
        self.assertEqual(set(p['ranking'][:20]),set(range(1,21)))
        self.assertGreater(p['coefficients']['hot_number'],0)
        self.assertLess(p['coefficients']['cold_number'],0)
        self.assertEqual(p['training_periods'],30);self.assertFalse(p['fallback'])
        self.assertEqual(p['score_kind'],'regularized_rank_signal_not_probability')

    def test_insufficient_history_uses_deterministic_zero_signal_not_a_fitted_claim(self):
        model=RidgeRanker(small_config(weight_window=40));model.observe('2020001',signal(),range(1,21))
        a=model.predict('2020002',signal(),'2020001');b=model.predict('2020002',signal(),'2020001')
        self.assertEqual(a,b);self.assertTrue(a['fallback'])
        self.assertTrue(all(v==0 for v in a['scores']));self.assertEqual(set(a['ranking']),set(range(1,81)))

    def test_training_window_is_bounded_and_refit_cadence_preserves_previous_coefficients(self):
        model=RidgeRanker(small_config(weight_window=35))
        for i in range(40):model.observe(str(2020001+i),signal(),range(1,21))
        a=model.predict('2020041',signal(),'2020040',refit=True)
        model.observe('2020041',signal(),range(61,81))
        b=model.predict('2020042',signal(),'2020041')
        c=model.predict('2020042',signal(),'2020041',refit=True)
        self.assertEqual(a['coefficients'],b['coefficients']);self.assertEqual(b['training_cutoff'],'2020040')
        self.assertEqual(c['training_cutoff'],'2020041');self.assertEqual(c['training_periods'],35)
        self.assertEqual(c['training_first_issue'],'2020007');self.assertEqual(len(model.history),35)

    def test_invalid_labels_scores_and_false_data_cutoffs_are_rejected(self):
        model=RidgeRanker(small_config());model.observe('2020002',signal(),range(1,21))
        for issue,cutoff in [('2020003','2020001'),('2020002','2020002')]:
            with self.assertRaises(ValueError):model.predict(issue,signal(),cutoff)
        with self.assertRaises(ValueError):model.observe('2020002',signal(),range(1,21))
        with self.assertRaises(ValueError):model.observe('2020003',signal(),[1]*20)
        with self.assertRaises(ValueError):model.predict('2020003',np.full((7,80),np.nan),'2020002')
        self.assertEqual(len(model.history),1)

    def test_current_outcome_and_all_future_outcomes_do_not_change_current_prediction(self):
        records=sample_history(85);config=small_config(weight_window=40)
        original=list(rolling_rank_forecasts(records[:70],config))
        changed=list(records);changed[60:]=[replace(r,numbers=frozenset(range(61,81))) for r in changed[60:]]
        alternative=list(rolling_rank_forecasts(changed,config))
        for i in range(31):self.assertEqual(original[i],alternative[i]) # through target index60
        reference=list(rolling_forecasts(records[:70],config))
        self.assertEqual([f for f,c in original],reference)

    def test_diagnostics_report_true_rank_positions_and_uniform_references(self):
        d=rank_diagnostics(list(range(1,81)),list(range(1,11))+list(range(71,81)))
        self.assertEqual(d['mean_winning_rank'],40.5);self.assertEqual(d['minimum_prefix_for_all'],80)
        self.assertEqual(d['rank_span'],79);self.assertEqual([r['hits'] for r in d['top_k']],[10]*4)
        self.assertEqual(d['top_k'][1]['uniform_expected_hits'],5)
        bottom=rank_diagnostics(list(range(1,81)),range(61,81))
        self.assertEqual(bottom['rank_span'],19);self.assertEqual(bottom['top_k'][1]['hits'],0)

    def test_pending_rank_diagnostics_and_missing_evidence_do_not_create_zero_hits(self):
        d=rank_diagnostics(list(range(1,81)))
        self.assertEqual(d['status'],'pending');self.assertIsNone(d['winning_ranks'])
        self.assertTrue(all(row['hits'] is None and row['hit_numbers'] is None for row in d['top_k']))
        with self.assertRaises(ValueError):rank_diagnostics([1]*80,range(1,21))

    def test_full_report_keeps_all_comparisons_and_never_auto_promotes_historical_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace=Path(tmp)/'trace.gz';r=evaluate(sample_history(80),small_config(weight_window=40),trace)
            self.assertEqual(r['periods'],50);self.assertEqual(r['inference']['family_size'],15)
            self.assertEqual(set(r['strategies']),{'ridge','fusion','uniform'})
            self.assertFalse(r['gate']['default_replacement_allowed']);self.assertTrue(r['gate']['prospective_confirmation_required'])
            self.assertEqual(r['policy'],POLICY)
            with gzip.open(trace,'rt') as handle:
                for line in handle:
                    row=json.loads(line);self.assertLess(row['data_cutoff'],row['issue'])
                    self.assertLess(row['candidate']['training_cutoff'],row['issue'])

    def test_rank_report_endpoint_checks_digest_and_limits_downloads(self):
        with client_fixture() as (client,root,records), patch('src.web.review_api.DATA_ROOT',root):
            self.assertFalse(client.get('/api/recommendations/rank-focus').json()['available'])
            path=root/'rank_focus/report-v1.json';write_new(path,{'mode':'retrospective_exploratory','periods':1})
            r=client.get('/api/recommendations/rank-focus');self.assertEqual(r.status_code,200)
            self.assertTrue(r.json()['available']);self.assertEqual(r.json()['payload']['periods'],1)
            self.assertEqual(client.get('/api/recommendations/rank-focus/files/report-v1.json').status_code,200)
            self.assertEqual(client.get('/api/recommendations/rank-focus/files/auth.json').status_code,404)
            content=json.loads(path.read_text());content['payload']['periods']=2;path.write_text(json.dumps(content))
            self.assertEqual(client.get('/api/recommendations/rank-focus').status_code,409)

    def test_read_only_archive_diagnostics_preserve_frozen_ranking_and_all_existing_strategies(self):
        records=sample_history(40);config=small_config(pick_n=10,top_k=30,tickets=5)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_to_csv(records,root/'kl8_history.csv')
            daily_freeze(root,records,{'research':config.to_dict(),'efficiency_version':4},clock=lambda:datetime(2020,2,10,2,tzinfo=timezone.utc))
            path=root/'recommendations/daily/2020041.json';before=path.read_bytes()
            with patch('src.recommendations.forecast_next',side_effect=AssertionError('no new forecast on read')):
                d=issue_detail(root,'2020041')
            self.assertEqual(len(d['strategies']),62);self.assertEqual(d['strategy'],'efficiency:model:4')
            self.assertEqual(d['rank_quality']['status'],'pending');self.assertEqual(path.read_bytes(),before)
