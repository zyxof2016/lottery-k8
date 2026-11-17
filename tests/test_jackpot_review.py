from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.fetcher import DrawRecord, save_to_csv
from src.jackpot_review import ticket_review
from src.recommendations import review_tickets
from src.research.audit import digest, write_new


class JackpotTicketReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.draw = set(range(1, 21))

    def report(self, tickets, issue='2026292', pending=False):
        draw = None if pending else self.draw
        save_to_csv([] if pending else [DrawRecord(issue, date(2026, 11, 2), frozenset(draw))],
                    self.data / 'kl8_history.csv')
        detail = review_tickets(tickets, draw, issue=issue)
        report = {'periods': [{'issue': issue, 'status': 'pending' if pending else 'settled',
            'source_sha256': 'original-frozen-file', 'rows': [{'key': 'original', 'tickets': tickets,
            'summary': detail['summary'], 'ticket_hits': None if pending else [t['hits'] for t in detail['tickets']]}]}]}
        report['content_sha256'] = digest(report)
        return report

    def test_each_ticket_has_exact_hits_nonwinners_and_distance_without_changing_source(self):
        tickets = [list(range(1, 6)) + list(range(21, 26)), list(range(1, 7)) + list(range(21, 25))]
        report = self.report(tickets)
        original = deepcopy(report)
        result = ticket_review(report, self.data)
        self.assertEqual(report, original)
        self.assertEqual(result['trial_content_sha256'], report['content_sha256'])
        period = result['periods'][0]
        self.assertEqual(period['source_sha256'], 'original-frozen-file')
        self.assertEqual(period['draw_numbers'], list(range(1, 21)))
        row = period['rows'][0]
        self.assertEqual(row['best_ticket_indices'], [2])
        for ticket, hits, prize in zip(row['tickets'], (5, 6), (3, 5)):
            self.assertEqual(ticket['hits'], hits)
            self.assertEqual(ticket['distance_to_top'], 10 - hits)
            self.assertEqual(set(ticket['hit_numbers']), set(ticket['numbers']) & self.draw)
            self.assertEqual(set(ticket['nonwinning_numbers']), set(ticket['numbers']) - self.draw)
            self.assertEqual(ticket['total_prize'], prize)
        self.assertEqual(result['content_sha256'], digest({k: v for k, v in result.items() if k != 'content_sha256'}))

    def test_pending_results_remain_unknown_and_all_tied_best_tickets_are_retained(self):
        tickets = [list(range(1, 6)) + list(range(21, 26))] * 2
        pending = ticket_review(self.report(tickets, pending=True), self.data)['periods'][0]
        self.assertIsNone(pending['draw_numbers'])
        self.assertEqual(pending['rows'][0]['best_ticket_indices'], [])
        for ticket in pending['rows'][0]['tickets']:
            for key in ('hits', 'hit_numbers', 'nonwinning_numbers', 'distance_to_top', 'total_prize'):
                self.assertIsNone(ticket[key])
        settled = ticket_review(self.report(tickets), self.data)['periods'][0]['rows'][0]
        self.assertEqual(settled['best_ticket_indices'], [1, 2])
        self.assertFalse(pending['rows'][0]['prize_split']['known'])
        self.assertEqual(settled['prize_split'], {'known': True, 'zero_hit_tickets': 0, 'zero_hit_prize': 0,
            'awarded_positive_tickets': 2, 'awarded_positive_prize': 6, 'only_zero_hit_prize': False})

    def test_prize_split_separates_zero_hit_consolation_from_positive_hits(self):
        missed = list(range(21, 31))
        mixed = ticket_review(self.report([list(range(1, 6)) + list(range(21, 26)), missed]), self.data)
        split = mixed['periods'][0]['rows'][0]['prize_split']
        self.assertEqual(split, {'known': True, 'zero_hit_tickets': 1, 'zero_hit_prize': 2,
            'awarded_positive_tickets': 1, 'awarded_positive_prize': 3, 'only_zero_hit_prize': False})
        only_zero = ticket_review(self.report([missed, list(range(31, 41))]), self.data)
        self.assertEqual(only_zero['periods'][0]['rows'][0]['prize_split']['only_zero_hit_prize'], True)
        self.assertEqual(only_zero['periods'][0]['rows'][0]['prize_split']['zero_hit_prize'], 4)

    def test_zero_hit_prize_and_unconfirmed_floating_top_are_distinct(self):
        tickets = [list(range(21, 31)), list(range(1, 11))]
        rows = ticket_review(self.report(tickets), self.data)['periods'][0]['rows'][0]['tickets']
        self.assertEqual(rows[0]['total_prize'], 2)
        self.assertEqual(rows[0]['distance_to_top'], 10)
        self.assertEqual(rows[1]['result'], 'floating_top')
        self.assertEqual(rows[1]['distance_to_top'], 0)
        self.assertIsNone(rows[1]['total_prize'])
        split = ticket_review(self.report(tickets), self.data)['periods'][0]['rows'][0]['prize_split']
        self.assertFalse(split['known'])
        self.assertIsNone(split['zero_hit_prize'])

    def test_issue_versioned_awards_and_verified_official_amounts_use_shared_settlement(self):
        tickets = [list(range(1, 9)) + [21, 22]]
        for issue, expected in (('2025349', 800), ('2025350', 720)):
            result = ticket_review(self.report(tickets, issue), self.data)
            self.assertEqual(result['periods'][0]['rows'][0]['tickets'][0]['total_prize'], expected)
        report = self.report(tickets)
        official = {'issue': '2026292', 'date': '2026-11-02', 'draw_numbers': list(range(1, 21)),
                    'grades': {'10:8': {'amount': 700, 'winners': 1}}}
        write_new(self.data / 'official_prizes/2026292.json', official)
        report['periods'][0]['rows'][0]['summary'] = review_tickets(tickets, self.draw, issue='2026292',
            official={'payload': official, 'sha256': digest(official)})['summary']
        result = ticket_review(report, self.data)['periods'][0]['rows'][0]
        self.assertEqual(result['tickets'][0]['total_prize'], 700)
        self.assertEqual(result['prize_basis'], 'official_base_awards')

    def test_inconsistent_summary_hits_or_draw_state_fail_closed(self):
        report = self.report([list(range(1, 6)) + list(range(21, 26))])
        for mutate in (lambda p: p.update(status='pending'),
                       lambda p: p['rows'][0]['summary'].update(total_prize=999),
                       lambda p: p['rows'][0].update(ticket_hits=[10])):
            altered = deepcopy(report)
            mutate(altered['periods'][0])
            with self.assertRaises(ValueError):
                ticket_review(altered, self.data)

    def test_missing_trial_stays_empty_without_fabricating_tickets(self):
        result = ticket_review({'available': False, 'periods': []}, self.data)
        self.assertEqual(result['periods'], [])
        self.assertIsNone(result['trial_content_sha256'])
