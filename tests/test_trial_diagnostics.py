import copy
import math
import unittest

from src.recommendations import review_tickets
from src.trial_diagnostics import score_evidence, stability_summary


class ScoreEvidenceTests(unittest.TestCase):
    def test_flat80_keeps_original_tie_order_without_claiming_preference(self):
        order = list(range(80,0,-1))
        before = order.copy();summary, rows = score_evidence([.25]*80,order,20)
        self.assertEqual(order,before);self.assertTrue(summary['flat'])
        self.assertEqual(summary['unique_values'],1)
        self.assertEqual(summary['boundary']['selected_from_tie'],20)
        self.assertTrue(summary['boundary']['cuts_tie_group'])
        self.assertEqual(rows[80]['score_tie_count'],80)
        self.assertEqual((rows[1]['score_tie_first_rank'],rows[1]['score_tie_last_rank']),(1,80))

    def test_tie_straddling_budget_has_correct_shared_rank_interval(self):
        p = [.3]*10+[.25]*60+[.2]*10
        s,rows = score_evidence(p,list(range(1,81)),20)
        self.assertFalse(s['flat']);self.assertEqual(s['boundary']['selected_from_tie'],10)
        self.assertEqual((rows[15]['score_tie_first_rank'],rows[15]['score_tie_last_rank']),(11,70))
        self.assertEqual(rows[15]['score_tie_count'],60)

    def test_missing_scores_are_unknown_instead_of_fabricated_uniform(self):
        s,rows = score_evidence(None,list(range(1,81)),20)
        self.assertFalse(s['available']);self.assertNotIn('flat',s);self.assertEqual(rows,{})

    def test_malformed_nonfinite_and_wrong_total_scores_are_rejected(self):
        invalid = [[.25]*79,[.8]*80,[True]+[.25]*79,[math.nan]+[.25]*79,[math.inf]+[.25]*79,[0]+[.25]*79]
        for probabilities in invalid:
            with self.subTest(values=probabilities[:2]), self.assertRaises(ValueError):
                score_evidence(probabilities,list(range(1,81)),20)

    def test_ranking_cannot_disagree_with_archived_estimates(self):
        with self.assertRaisesRegex(ValueError,'原排名不一致'):
            score_evidence([.2]*40+[.3]*40,list(range(1,81)),20)


class StabilityTests(unittest.TestCase):
    def row(self,issue,hits,prize,*,complete=True,zero_only=False,flat=False):
        return {'issue':issue,'key':'model','label':'candidate','size':20,'source_sha256':issue,
            'summary':{'covered_winner_count':hits,'total_prize':prize,'prize_complete':complete,'cost':4},
            'score_evidence':{'available':True,'flat':flat},
            'tickets':[{'hits':0 if zero_only else hits,'result':'fixed_prize' if prize else 'no_prize'}]}

    def test_jackpot_concentration_and_zero_hit_only_awards_are_separate(self):
        rows=[self.row('2026282',0,2,zero_only=True),self.row('2026280',7,80,flat=True),self.row('2026281',4,0)]
        original=copy.deepcopy(rows);r=stability_summary('model',rows)
        self.assertEqual(rows,original);self.assertEqual(r['positive_hit_prize_periods'],1)
        self.assertEqual(r['zero_hit_prize_only_periods'],1);self.assertEqual(r['any_prize_periods'],2)
        self.assertEqual(r['maximum_period_prize'],80);self.assertAlmostEqual(r['maximum_prize_share'],80/82)
        self.assertEqual(r['flat_score_periods'],1);self.assertEqual(r['score_evidence_periods'],3)
        self.assertEqual([x['issue'] for x in r['rows']],['2026280','2026281','2026282'])

    def test_unknown_floating_amount_does_not_manufacture_a_concentration_ratio(self):
        row=self.row('2026280',10,None,complete=False)
        row['tickets'][0]['result']='floating_top'
        r=stability_summary('model',[row]);self.assertIsNone(r['maximum_period_prize']);self.assertIsNone(r['maximum_prize_share'])
        self.assertEqual(r['positive_hit_prize_periods'],1)

    def test_no_awards_has_no_division_by_zero_or_false_full_concentration(self):
        r=stability_summary('model',[self.row('2026280',4,0)])
        self.assertEqual(r['maximum_period_prize'],0);self.assertIsNone(r['maximum_prize_share'])
        self.assertEqual(r['positive_hit_prize_periods'],0)

    def test_missing_evidence_is_not_counted_as_a_nonflat_score_period(self):
        row=self.row('2026280',4,0);row['score_evidence']={'available':False}
        r=stability_summary('model',[row]);self.assertEqual(r['score_evidence_periods'],0)


if __name__=='__main__':unittest.main()
