import copy
import unittest

from src.trial_replacement import replacement_diagnostics, replacement_summaries


def row(key, numbers, *, issue='2026285', eligible=True, timing=True):
    return {'key': key, 'label': key, 'family': 'number_model' if key.startswith('number:') else 'baseline',
        'size': 20, 'issue': issue, 'timing_eligible': timing, 'eligible': eligible,
        'source_sha256': key, 'summary': {'unique_numbers': numbers, 'coverage_count': 20, 'bets': 2, 'cost': 4}}


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row('model:20', list(range(1,21))),
                     row('number:a:20', list(range(11,31)))]

    def test_rescue_and_loss_balance_equals_actual_same_budget_hit_delta(self):
        draw = set(range(11,31)); before = copy.deepcopy(self.rows)
        exchanges, overlaps = replacement_diagnostics(self.rows, draw)
        r = exchanges[0]
        self.assertEqual(r['shared_numbers'], list(range(11,21)))
        self.assertEqual(r['added_numbers'], list(range(21,31)))
        self.assertEqual(r['removed_numbers'], list(range(1,11)))
        self.assertEqual(r['rescued_winners'], list(range(21,31)))
        self.assertEqual(r['lost_winners'], [])
        self.assertEqual(r['hit_delta'], r['candidate_hits']-r['reference_hits'])
        self.assertEqual(r['hit_delta'], 10); self.assertTrue(r['eligible'])
        self.assertEqual(overlaps[0]['common_count'],10)
        self.assertEqual(self.rows,before)

    def test_outcome_cannot_change_exchange_set_or_similarity_and_losses_are_not_hidden(self):
        positive, overlap = replacement_diagnostics(self.rows, range(11,31))
        negative, other = replacement_diagnostics(self.rows, range(1,21))
        for key in ('shared_numbers','added_numbers','removed_numbers','exchanged_count'):
            self.assertEqual(positive[0][key],negative[0][key])
        self.assertEqual(overlap,other)
        self.assertEqual(negative[0]['hit_delta'],-10)
        self.assertEqual(negative[0]['lost_winners'],list(range(1,11)))

    def test_pending_pool_structure_is_visible_without_zero_scoring(self):
        for r in self.rows:r['eligible']=False
        exchanges,_=replacement_diagnostics(self.rows,None)
        r=exchanges[0];self.assertEqual(r['exchanged_count'],10);self.assertFalse(r['eligible'])
        for k in ('rescued_winners','lost_winners','hit_delta','candidate_hits','reference_hits'):
            self.assertIsNone(r[k])
        self.assertEqual(replacement_summaries([{'replacements':exchanges}]),[])

    def test_same_pool_has_zero_exchange_and_perfect_selection_correlation(self):
        self.rows[1]['summary']['unique_numbers']=list(range(1,21))
        r,o=replacement_diagnostics(self.rows,range(1,21))
        self.assertEqual(r[0]['exchanged_count'],0);self.assertEqual(r[0]['hit_delta'],0)
        self.assertEqual(o[0]['selection_correlation'],1);self.assertEqual(o[0]['jaccard'],1)
        self.assertEqual(o[0]['uniform_expected_common'],5)

    def test_disjoint_pools_have_correct_negative_indicator_correlation(self):
        self.rows[1]['summary']['unique_numbers']=list(range(21,41))
        _,o=replacement_diagnostics(self.rows,None)
        self.assertEqual(o[0]['common_count'],0);self.assertEqual(o[0]['jaccard'],0)
        self.assertAlmostEqual(o[0]['selection_correlation'],-1/3)

    def test_uniform_remains_control_and_allocation_replicas_do_not_add_votes(self):
        uniform=row('uniform:20',list(range(21,41)))
        allocation=row('allocation:test',list(range(1,21)));allocation['family']='allocation'
        r,o=replacement_diagnostics([*self.rows,uniform,allocation],range(1,21))
        self.assertEqual(len(r),2);self.assertEqual(len(o),1)
        self.assertTrue(next(x for x in r if x['key']=='uniform:20')['is_uniform_control'])

    def test_unsigned_reference_or_candidate_cannot_manufacture_common_pair(self):
        for index in (0,1):
            rows=copy.deepcopy(self.rows);rows[index]['timing_eligible']=False
            r,o=replacement_diagnostics(rows,range(1,21))
            self.assertEqual(r,[]);self.assertEqual(o,[])

    def test_same_number_count_cost_and_bet_count_are_required(self):
        for key,value in [('cost',6),('bets',3),('coverage_count',19),('unique_numbers',list(range(1,20)))]:
            rows=copy.deepcopy(self.rows);rows[1]['summary'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                replacement_diagnostics(rows,range(1,21))

    def test_duplicates_are_rejected_and_flat_scores_are_labelled_without_exclusion(self):
        with self.assertRaises(ValueError):replacement_diagnostics([*self.rows,self.rows[1]],None)
        self.rows[1]['score_evidence']={'available':True,'flat':True}
        r,o=replacement_diagnostics(self.rows,None)
        self.assertTrue(r[0]['score_flat']);self.assertTrue(o[0]['second_score_flat'])

    def test_summary_uses_only_eligible_pairs_and_keeps_every_common_issue(self):
        pos,_=replacement_diagnostics(self.rows,range(11,31))
        neg,_=replacement_diagnostics(self.rows,range(1,21));neg[0]['issue']='2026284'
        pending,_=replacement_diagnostics(self.rows,None)
        excluded=copy.deepcopy(pos);excluded[0]['eligible']=False
        s=replacement_summaries([{'replacements':p} for p in (pos,neg,pending,excluded)])[0]
        self.assertEqual(s['periods'],2);self.assertEqual(s['issues'],['2026284','2026285'])
        self.assertEqual((s['better_periods'],s['tied_periods'],s['worse_periods']),(1,0,1))
        self.assertEqual(s['total_rescued_winners'],10);self.assertEqual(s['total_lost_winners'],10)
        self.assertEqual(s['total_hit_delta'],0);self.assertEqual(s['mean_hit_delta'],0)


if __name__=='__main__':unittest.main()
