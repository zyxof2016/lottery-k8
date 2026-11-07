import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.fetcher import DrawRecord
from src.optimizer import generate_optimized_portfolio
from src.play_math import PRIZE_TABLE, compound_bet_count, settle_tickets
from src.play_store import PlayRecord, load_play, save_play, settle_play_records


class SettlementTests(unittest.TestCase):
    def test_all_fixed_top_prizes_are_included_in_totals(self):
        for pick in range(1, 9):
            result = settle_tickets(pick, set(range(1, 21)), [list(range(1, pick + 1))])
            self.assertEqual(result['prize_fixed'], PRIZE_TABLE[pick][pick])
            self.assertTrue(result['hit_top'])

    def test_floating_jackpot_remains_separate(self):
        for pick in (9,10):
            result = settle_tickets(pick, set(range(1, 21)), [list(range(1, pick+1))])
            self.assertEqual(result['prize_fixed'], 0)
            self.assertTrue(result['hit_top'])
            self.assertEqual(result['floating_top_hits'],1)

    def test_mixed_optimized_plan_roundtrips_and_settles(self):
        _, tickets, _ = generate_optimized_portfolio('2020001', mode='barbell_hedge')
        self.assertEqual(sorted(map(len, tickets)), [4, 4, 4, 10, 10, 10, 10, 10])
        record = PlayRecord(id='a', created_at='2020-01-01', issue='2020001', pick_n=10,
                            mode='optimized', number_mode='fixed', master_seed=886688,
                            strategy_name='opt_barbell_hedge', rationale='', bet_count=8,
                            cost=16, top_prize_prob=1e-7, top_prize_odds=1e7, tickets=tickets)
        draw = frozenset(range(1, 21))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'records.json'
            save_play([record], path)
            self.assertEqual(settle_play_records([DrawRecord('2020001', date(2020, 1, 1), draw)], path), (1, 0))
            self.assertEqual(load_play(path)[0].prize_fixed, settle_tickets(10, draw, tickets, mixed=True)['prize_fixed'])

    def test_invalid_tickets_and_unbounded_combinations_are_rejected(self):
        for ticket in ([1, 1], [0, 81]):
            with self.assertRaises(ValueError):
                settle_tickets(2, set(range(1, 21)), [ticket])
        with self.assertRaises(ValueError):
            compound_bet_count(10, 40)


if __name__ == '__main__':
    unittest.main()
