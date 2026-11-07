import unittest

from src.primary_review import primary_review
from src.recommendations import review_tickets


class PrimaryReviewTests(unittest.TestCase):
    def fixture(self, draw):
        tickets = [list(range(i+1, i+11)) for i in range(0,40,10)]
        detail = review_tickets(tickets, draw)
        rows = [{'number': n, 'fusion_rank': n, 'gate_reason': 'frozen gate', 'selected': n<=40,
                 'in_candidate_pool': n<=45, 'draw_hit': None if draw is None else n in draw} for n in range(1,81)]
        return {'strategy': 'primary'}, detail, {'ranked_numbers': rows, 'reference_only': False}

    def test_loss_stages_account_for_all20_and_precision_is_not_recall(self):
        draw = list(range(1,7)) + list(range(41,55))
        result = primary_review(*self.fixture(draw), draw)
        self.assertEqual(result['covered_winner_count'], 6); self.assertEqual(result['missed_winner_count'],14)
        self.assertEqual(result['loss_stages']['candidate_not_ticketed'], list(range(41,46)))
        self.assertEqual(result['loss_stages']['outside_candidate_pool'], list(range(46,55)))
        self.assertEqual(result['observed_precision'], .15); self.assertEqual(result['observed_draw_coverage'], .3)
        self.assertEqual(result['ticket_hits'], [6,0,0,0]); self.assertEqual(result['repeated_positions'],0)

    def test_pending_does_not_manufacture_zero_hits_or_losses(self):
        result = primary_review(*self.fixture(None))
        for key in ('covered_winner_count', 'missed_winner_count', 'loss_stages', 'observed_precision', 'total_prize'):
            self.assertIsNone(result[key])
        self.assertEqual(result['ticket_hits'], [None]*4); self.assertEqual(result['status'], 'pending')

    def test_absent_primary_has_no_retrospective_replacement(self):
        self.assertIsNone(primary_review(None, {}, {}))

    def test_missing_evidence_is_kept_separate_from_known_pool_exclusion(self):
        draw = list(range(1,7)) + list(range(41,55)); p,d,e = self.fixture(draw)
        e['ranked_numbers'][40]['in_candidate_pool'] = None
        result = primary_review(p,d,e,draw)
        self.assertEqual(result['loss_stages']['unknown_evidence'],[41])
        self.assertNotIn(41,result['loss_stages']['candidate_not_ticketed'])


if __name__ == '__main__': unittest.main()
