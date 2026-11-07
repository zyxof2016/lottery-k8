import unittest
import tempfile
from datetime import datetime,timezone
from pathlib import Path

from src.play_math import expected_fixed_prize_single
from src.recommendations import review_tickets
from src.ticket_objective import METHODS, allocate, exact_uniform_reference, observations
from scripts.review_ticket_objective import evaluate
from scripts.freeze_ticket_trial import build_plans,publish,publication_stamp
from src.fetcher import save_to_csv
from src.recommendations import archive_interactive,daily_freeze,issue_detail
from src.research.audit import read_checked
from unittest.mock import patch
from test_research import sample_history, small_config


class TicketObjectiveTests(unittest.TestCase):
    def test_every_rule_preserves_budget_union_and_exposure(self):
        pool=list(range(40,0,-1))
        for method in METHODS:
            tickets=allocate(pool,method)
            self.assertEqual(len(tickets),4)
            self.assertTrue(all(len(t)==10 for t in tickets))
            self.assertEqual(sorted(n for t in tickets for n in t),sorted(pool))
            self.assertEqual(tickets,allocate(tuple(pool),method))
        self.assertEqual(set(allocate(pool,'rank_blocks')[0]),set(pool[:10]))
        self.assertEqual(set(allocate(pool,'top_heavy')[0]),set(pool[:10]))

    def test_invalid_pools_and_unknown_rules_rejected(self):
        for pool in (list(range(39)),[1]*40,list(range(42,82)),list(range(1,40))+[True]):
            with self.assertRaises(ValueError):allocate(pool,'snake')
        with self.assertRaises(ValueError):allocate(range(1,41),'unknown')

    def test_exact_null_matches_hypergeometric_expectation_and_probability_identities(self):
        for legacy,issue in ((True,'2025349'),(False,'2025350')):
            r=exact_uniform_reference(legacy)
            self.assertAlmostEqual(r['fixed_prize'],4*expected_fixed_prize_single(10,issue),places=11)
            self.assertAlmostEqual(r['any_prize'],r['at_least5']+r['zero_only_prize'],places=12)
            self.assertGreater(r['at_least5'],r['at_least6'])
            self.assertTrue(0<r['at_least6']<r['any_prize']<1)
            self.assertEqual(r['covered_winners'],10)
        self.assertEqual(exact_uniform_reference(True)['at_least5'],exact_uniform_reference(False)['at_least5'])

    def test_observed_prizes_and_coverage_match_authoritative_review(self):
        for method in METHODS:
            tickets=allocate(range(1,41),method)
            for draw in (range(1,21),range(20,40),range(61,81)):
                for issue in ('2025349','2025350'):
                    actual=observations(tickets,draw,issue)
                    reference=review_tickets(tickets,draw,issue=issue)['summary']
                    self.assertEqual(actual['fixed_prize'],reference['fixed_prize'])
                    self.assertEqual(actual['max_hits'],reference['max_ticket_hits'])
                    self.assertEqual(actual['covered_winners'],reference['covered_winner_count'])
                    self.assertEqual(actual['at_least5'],float(reference['max_ticket_hits']>=5))
                    self.assertEqual(actual['floating_top_tickets'],reference['floating_top_tickets'])

    def test_report_uses_same_pool_and_joint_comparisons_without_promoting(self):
        records=sample_history(55)
        rows=[{'issue':r.issue,'data_cutoff':records[i-1].issue,'ranking':list(range(1,81)),
               'draw_numbers':sorted(r.numbers)} for i,r in enumerate(records) if i>=10]
        report=evaluate(rows,small_config())
        self.assertEqual(report['periods'],45)
        self.assertEqual(report['joint_comparison_count'],60)
        self.assertFalse(report['default_replacement_allowed'])
        for m in METHODS:
            self.assertEqual(report['strategies'][m]['mean']['covered_winners'],report['strategies']['snake']['mean']['covered_winners'])
        self.assertFalse(report['latest_replay']['new_methods_actual_issued'])
        for phase in ('inference','final_segment_inference'):
            for key,row in report[phase]['comparisons'].items():
                if key.endswith('/fixed_prize'):
                    self.assertIsNone(row['p_holm_joint'])
                    self.assertIsNone(row['ci95'])

    def test_research_trials_explain_actual_frozen_pool_and_keep_daily_immutable(self):
        records=sample_history(40);config=small_config(top_k=30,pick_n=10,tickets=5)
        clock=lambda:datetime(2020,2,10,2,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp);save_to_csv(records,data/'kl8_history.csv')
            daily_freeze(data,records,{'research':config.to_dict(),'efficiency_version':4},clock=clock)
            path=data/'recommendations/daily/2020041.json';raw=path.read_bytes();parent=read_checked(path)
            source=Path('src/ticket_objective.py').read_text()
            plans=build_plans(parent['payload'],parent['sha256'],source,'a'*64)
            self.assertEqual(len(plans),3)
            for plan in plans:
                result=archive_interactive(data,plan,records,clock=clock)
                detail=issue_detail(data,'2020041','interactive:'+result['archive_id'])
                self.assertEqual(detail['detail']['summary']['coverage_count'],40)
                self.assertEqual(detail['detail']['summary']['repeated_number_positions'],0)
                self.assertEqual(detail['number_explanation']['selection_kind'],'rank_prefix')
                self.assertEqual(detail['number_explanation']['evidence_status'],'weighted_scores_and_frozen_ranking')
                self.assertTrue(detail['detail']['pool_metadata']['research_only'])
                self.assertTrue(all(n['draw_hit'] is None for n in detail['detail']['numbers']))
                self.assertFalse(result['known_outcome_at_generation'])
            self.assertEqual(path.read_bytes(),raw)
            before={p:p.read_bytes() for p in data.rglob('*.json')}
            for stamp in (None,{'signed_at':'2020-02-10T13:00:00+00:00'}):
                with patch('scripts.freeze_ticket_trial.verify_timestamp',return_value=stamp):
                    with self.assertRaises(ValueError):publish(data,source,'a'*64,clock=clock,dry_run=True)
            self.assertEqual(before,{p:p.read_bytes() for p in data.rglob('*.json')})

    def test_same_second_token_gets_later_supplement_without_overwriting_evidence(self):
        published=datetime(2020,2,10,2,0,0,500000,tzinfo=timezone.utc)
        cutoff=datetime(2020,2,10,12,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original.json';path.write_bytes(b'original sealed bytes')
            token=path.with_suffix('.json.tsr');token.write_bytes(b'first-token')
            first={'signed_at':'2020-02-10T02:00:00+00:00'}
            later={'signed_at':'2020-02-10T02:00:02+00:00'}
            def stamp(p):
                if p==path:return first
                self.assertEqual(p.read_bytes(),path.read_bytes())
                p.with_suffix('.json.tsr').write_bytes(b'later-token')
                return later
            with patch('scripts.freeze_ticket_trial.stamp_file',side_effect=stamp), \
                 patch('scripts.freeze_ticket_trial.verify_timestamp',return_value=later), \
                 patch('scripts.freeze_ticket_trial.time.sleep'):
                result,supplement=publication_stamp(path,published,cutoff)
                self.assertEqual(result,later)
                self.assertEqual(supplement.read_bytes(),b'later-token')
                self.assertEqual(publication_stamp(path,published,cutoff),(later,supplement))
            self.assertEqual(path.read_bytes(),b'original sealed bytes')
            self.assertEqual(token.read_bytes(),b'first-token')


if __name__=='__main__':unittest.main()
