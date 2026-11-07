import unittest
from src.budget_review import TIERS, aggregate_budget_steps, capacity_audit, issued_budget_curve
from src.efficiency import partition_cover
from src.recommendations import review_tickets


class BudgetReviewTests(unittest.TestCase):
    def plans(self,sizes=(20,25,30,35,40,50,60,70),draw=None):
        return {TIERS[n]:review_tickets(partition_cover(list(range(1,n+1))),draw,issue='2026278') for n in sizes}

    def test_capacity_bound_and_pigeonhole_limit(self):
        a=capacity_audit(partition_cover(list(range(1,41))))
        self.assertEqual((a['unique_capacity_bound'],a['unique_numbers'],a['capacity_gap']),(40,40,0))
        self.assertTrue(a['attains_capacity']);self.assertEqual(a['minimum_bets_for_same_union'],4)
        self.assertEqual(capacity_audit(partition_cover(list(range(1,26))))['capacity_gap'],5)
        nine=partition_cover(list(range(1,81)))+[list(range(1,11))]
        a=capacity_audit(nine);self.assertEqual(a['unique_capacity_bound'],80)
        self.assertEqual(a['repeated_positions'],10);self.assertTrue(a['attains_capacity'])

    def test_actual_tiers_only_and_stable_choice_independent_of_outcome(self):
        plans=self.plans((30,40))
        a=issued_budget_curve(plans,range(1,21));b=issued_budget_curve(plans,range(61,81))
        self.assertEqual([r['size'] for r in a['rows']],[30,40])
        self.assertEqual([r['numbers'] for r in a['rows']],[r['numbers'] for r in b['rows']])
        self.assertEqual(len(a['steps']),1);self.assertTrue(a['actual_recommendations_only'])
        self.assertIsNone(issued_budget_curve({'fusion_adaptive':next(iter(plans.values()))}))

    def test_same_cost_expansion_has_no_division_by_zero(self):
        r=issued_budget_curve(self.plans(),range(11,31))
        step=next(s for s in r['steps'] if (s['from_size'],s['to_size'])==(25,30))
        self.assertEqual(step['cost_delta'],0);self.assertTrue(step['same_cost_more_numbers'])
        self.assertEqual(step['added_numbers'],list(range(26,31)))
        self.assertEqual(step['added_winners'],list(range(26,31)))
        self.assertEqual(step['hit_delta'],5);self.assertIsNone(step['extra_hit_per_extra_yuan'])
        self.assertEqual(step['dropped_numbers'],[])

    def test_larger_pool_that_drops_winners_not_reported_as_no_loss(self):
        plans=self.plans((30,40),range(1,21))
        plans[TIERS[40]]=review_tickets(partition_cover(list(range(21,61))),range(1,21),issue='2026278')
        step=issued_budget_curve(plans,range(1,21))['steps'][0]
        self.assertFalse(step['preserves_original_union']);self.assertEqual(step['hit_delta'],-20)
        self.assertEqual(step['dropped_winners'],list(range(1,21)))
        self.assertEqual(step['added_winners'],[])

    def test_pending_masks_even_previously_supplied_outcome_labels(self):
        r=issued_budget_curve(self.plans(draw=range(1,21)))
        self.assertTrue(all(row['covered_winner_count'] is None and row['total_prize'] is None for row in r['rows']))
        self.assertTrue(all(s['hit_delta'] is None and s['net_delta'] is None and s['added_winners'] is None for s in r['steps']))
        self.assertTrue(all(s['cost_delta']>=0 for s in r['steps']))

    def test_aggregation_uses_only_common_eligible_periods_and_complete_prizes(self):
        curve=issued_budget_curve(self.plans((30,40)),range(11,31))
        rows=[{'issue':'2026278','eligible_for_aggregate':True,'budget_curve':curve},
              {'issue':'2026277','eligible_for_aggregate':False,'budget_curve':curve},
              {'issue':'2026276','eligible_for_aggregate':True,'budget_curve':None}]
        s=next(s for s in aggregate_budget_steps(rows) if (s['from_size'],s['to_size'])==(30,40))
        self.assertEqual(s['issues'],['2026278']);self.assertEqual(s['periods'],1)
        self.assertEqual(s['total_cost_delta'],2);self.assertTrue(s['preserves_original_union_all'])
        for row in rows:row['eligible_for_aggregate']=False
        s=aggregate_budget_steps(rows)[0];self.assertEqual(s['periods'],0)
        self.assertIsNone(s['mean_hit_delta']);self.assertIsNone(s['complete_net_delta'])

    def test_bad_archived_tier_or_draw_refused(self):
        p=self.plans((30,));p[TIERS[25]]=p.pop(TIERS[30])
        with self.assertRaises(ValueError):issued_budget_curve(p)
        for draw in ([1], [True,*range(2,21)],list(range(2,22))+[81]):
            with self.assertRaises(ValueError):issued_budget_curve(self.plans(),draw)
        for ts in ([],[[1,1]],[[True]],[[81]]):
            with self.assertRaises(ValueError):capacity_audit(ts)

    def test_unknown_prize_not_converted_to_zero_in_pair(self):
        plans=self.plans((30,40),range(1,21));plans[TIERS[40]]['summary'].update(total_prize=None,net_profit=None)
        step=issued_budget_curve(plans,range(1,21))['steps'][0]
        self.assertIsNone(step['net_delta']);self.assertIsNone(step['prize_delta'])
        s=next(s for s in aggregate_budget_steps([{'issue':'2026278','eligible_for_aggregate':True,
            'budget_curve':issued_budget_curve(plans,range(1,21))}]) if s['from_size']==30)
        self.assertEqual(s['prize_complete_pairs'],0);self.assertIsNone(s['complete_net_delta'])
