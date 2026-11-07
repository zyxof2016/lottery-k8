from collections import Counter
import json
import unittest
from unittest.mock import patch

from src.compound11 import return_tickets
from src.compound11_followup import BASELINE, RETURN, followup, issued_row
from src.play_math import expand_compound
from src.recommendations import presets, review_tickets
from src.research.audit import digest, read_checked
import test_live_review as fixture


class Compound11FollowupTests(unittest.TestCase):
    def row(self, draw, *, missing=False, eligible=True, candidate_pool=None):
        original = list(range(1,12)); candidate = candidate_pool or original
        details = {BASELINE:review_tickets(expand_compound(10,original),draw,issue='2026287')}
        if not missing:
            details[RETURN] = review_tickets(return_tickets(candidate),draw,issue='2026287')
        source = {'issue':'2026287','status':'pending' if draw is None else 'settled',
                  'eligible_for_aggregate':draw is not None and eligible,
                  'exclusion_reasons':[] if eligible else ['unsigned'],
                  'archive_sha256':'original-source','raw_file':'/original.json'}
        return issued_row(source,details)

    def test_five_hits_same_pool_cash_difference_and_eight_copies_are_preserved(self):
        row = self.row({5,6,7,8,9}|set(range(21,36)))
        self.assertTrue(row['pair_eligible'])
        self.assertEqual(row['baseline']['hits'],row['return_allocation']['hits'])
        self.assertEqual(row['baseline']['total_prize'],18)
        self.assertEqual(row['return_allocation']['total_prize'],33)
        self.assertEqual([g['multiple'] for g in row['return_allocation']['ticket_groups']],[8,1,1,1])
        report = followup([row])
        self.assertEqual(report['paired']['mean_hit_delta'],0)
        self.assertEqual(report['paired']['total_net_delta'],15)
        self.assertEqual(report['baseline']['break_even_rate'],0)
        self.assertEqual(report['return_allocation']['break_even_rate'],1)

    def test_missing_and_pending_are_not_scored_or_reconstructed(self):
        with patch('src.optimizer.generate_optimized_portfolio',side_effect=AssertionError('no generation')):
            old = self.row(set(range(21,41)),missing=True)
            pending = self.row(None)
            report = followup([old,pending])
        self.assertIsNone(old['return_allocation'])
        self.assertIsNone(pending['return_allocation']['hits'])
        self.assertIsNone(pending['return_allocation']['total_prize'])
        self.assertEqual(report['return_allocation']['periods'],0)
        self.assertEqual(report['return_allocation']['pending_periods'],1)
        self.assertIsNone(report['return_allocation']['break_even_rate'])
        self.assertIsNone(report['return_allocation']['net_profit'])
        self.assertEqual(report['paired']['periods'],0)

    def test_paired_summaries_use_identical_periods_even_when_original_has_more_history(self):
        old=self.row(set(range(21,41)),missing=True)
        current=self.row({5,6,7,8,9}|set(range(21,36)))
        report=followup([old,current,self.row(None)])
        self.assertEqual(report['baseline']['periods'],2)
        self.assertEqual(report['return_allocation']['periods'],1)
        for key in ('baseline','return_allocation'):
            self.assertEqual(report['paired'][key]['periods'],1)
            self.assertEqual(report['paired'][key]['total_cost'],22)
        self.assertEqual(report['paired']['baseline']['break_even_periods'],0)
        self.assertEqual(report['paired']['return_allocation']['break_even_periods'],1)

    def test_zero_hit_refund_is_recovery_without_profit(self):
        report = followup([self.row(set(range(21,41)))])
        for key in ('baseline','return_allocation'):
            self.assertEqual(report[key]['mean_hits'],0)
            self.assertEqual(report[key]['break_even_periods'],1)
            self.assertEqual(report[key]['profitable_periods'],0)
            self.assertEqual(report[key]['net_profit'],0)

    def test_unknown_floating_award_does_not_enter_cash_denominator_as_zero(self):
        report = followup([self.row(set(range(1,21)))])
        self.assertEqual(report['return_allocation']['periods'],1)
        self.assertEqual(report['return_allocation']['prize_complete_periods'],0)
        self.assertIsNone(report['return_allocation']['total_prize'])
        self.assertIsNone(report['return_allocation']['break_even_rate'])
        self.assertIsNone(report['paired']['total_net_delta'])

    def test_unsigned_and_different_pools_never_form_eligible_pairs(self):
        excluded = followup([self.row(set(range(21,41)),eligible=False)])
        self.assertEqual(excluded['baseline']['periods'],0)
        self.assertEqual(excluded['paired']['periods'],0)
        changed = followup([self.row(set(range(21,41)),candidate_pool=list(range(40,51)))])
        self.assertFalse(changed['rows'][0]['same_pool_same_budget'])
        self.assertEqual(changed['paired']['periods'],0)
        self.assertEqual(changed['return_allocation']['periods'],1)

    def test_named_preset_rejects_lost_multipliers(self):
        details = {RETURN:review_tickets(expand_compound(10,list(range(1,12))),None)}
        with self.assertRaises(ValueError):issued_row({},details)

    def test_daily_preset_uses_same_pool_mode_and_budget_as_original(self):
        for mode in ('fixed','per_issue'):
            plans = presets('2026288',886688,mode,version=2)
            self.assertEqual(len(plans),11)
            a,b = plans[BASELINE]['tickets'],plans[RETURN]['tickets']
            self.assertEqual({n for t in a for n in t},{n for t in b for n in t})
            self.assertEqual(len(a),len(b));self.assertEqual(len(b),11)
            self.assertEqual(sorted(Counter(tuple(t) for t in b).values()),[1,1,1,8])
            self.assertEqual(plans[RETURN]['number_mode'],mode)
            legacy = presets('2026288',886688,mode)
            self.assertNotIn(RETURN,legacy)
            self.assertEqual({k:v for k,v in plans.items() if k != RETURN},legacy)
        for version in (0,3,True):
            with self.assertRaises(ValueError):presets('2026288',886688,'fixed',version=version)


class Compound11PublicationTests(unittest.TestCase):
    setUp = fixture.LiveReviewTests.setUp
    freeze = fixture.LiveReviewTests.freeze
    settle = fixture.LiveReviewTests.settle
    stamped = fixture.LiveReviewTests.stamped
    ledger = fixture.LiveReviewTests.ledger

    def test_existing_daily_is_immutable_and_only_next_new_archive_gains_preset(self):
        path = self.freeze()
        envelope = read_checked(path);del envelope['payload']['presets'][RETURN]
        envelope['sha256'] = digest(envelope['payload']);path.write_text(json.dumps(envelope))
        before = path.read_bytes()
        self.freeze();self.assertEqual(path.read_bytes(),before)
        self.settle();new = self.freeze()
        self.assertIn(RETURN,read_checked(new)['payload']['presets'])
        self.assertEqual(read_checked(new)['payload']['preset_version'],2)
        self.assertEqual(path.read_bytes(),before)
        report = self.ledger()['compound11_monitor']
        self.assertEqual(report['baseline']['periods'],1)
        self.assertEqual(report['return_allocation']['periods'],0)
        self.assertEqual(report['return_allocation']['pending_periods'],1)
        self.assertEqual(report['paired']['periods'],0)

    def test_actual_signed_joint_period_counts_once_and_leaves_inputs_untouched(self):
        self.freeze();self.settle();self.freeze()
        before = {p:p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        report = self.ledger()['compound11_monitor']
        self.assertEqual(report['paired']['issues'],['2020041'])
        self.assertEqual(report['paired']['mean_hit_delta'],0)
        self.assertEqual(report['baseline']['periods'],1)
        self.assertEqual(report['return_allocation']['periods'],1)
        self.assertEqual(before,{p:p.read_bytes() for p in self.data.rglob('*') if p.is_file()})


if __name__ == '__main__':unittest.main()
