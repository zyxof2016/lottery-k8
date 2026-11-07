"""Differential checks against the preserved reference algorithms."""
import unittest
from unittest.mock import patch
import numpy as np
from src import native
from src.probability import _cached_portfolio
from src.research.scoring import score_experts
from src.research.pipeline import construct_tickets, make_forecast
from src.research.statistics import block_bootstrap_means
from src.play_math import settle_tickets
from test_research import sample_history, small_config


@unittest.skipUnless(native.available(), "build Rust kernels with cargo build --release")
class NativeTests(unittest.TestCase):
    def compare(self, fn, *args, **kwargs):
        accelerated = fn(*args, **kwargs)
        with patch.object(native, "_lib", None):
            reference = fn(*args, **kwargs)
        if isinstance(accelerated, np.ndarray):
            np.testing.assert_array_equal(accelerated, reference)
        else:
            self.assertEqual(accelerated, reference)

    def test_scores_tied_extremes_and_window_boundaries(self):
        history = sample_history(120)
        for length in (1, 15, 30, 120):
            for window in (1, 30, 200):
                self.compare(score_experts, history[:length], window)

    def test_ticket_construction_including_duplicate_fallback(self):
        config = small_config()
        pool = list(range(1, config.top_k+1))
        for alpha in (0., .5, 1.):
            for evidence in (np.ones(80), np.arange(80)/79):
                self.compare(construct_tickets, pool, evidence, config, alpha)

    def test_full_forecast_keeps_seeded_ties_and_rescue(self):
        config = small_config()
        scores = score_experts(sample_history(50), 30)
        self.compare(make_forecast, '2020051', scores, np.ones(7)/7, config, '2020050')

    def test_bootstrap_exact_stream_and_partial_last_block(self):
        rng = np.random.default_rng(421)
        for n, columns, width in ((41, 7, 10), (2, 1, 9), (120, 163, 20)):
            self.compare(block_bootstrap_means, rng.normal(size=(n,columns)), 199, width, 3129)

    def test_all_prize_tiers_mixed_tickets_and_high_bit(self):
        for pick in range(1,11):
            tickets = [list(range(81-pick,81))] * 8
            for hits in range(pick+1):
                self.compare(settle_tickets, pick, set(tickets[0][:hits]), tickets)
        self.compare(settle_tickets, 10, set(range(1,21)), [[1,2,3,4],list(range(11,21))]*8, mixed=True)

    def test_monte_carlo_unchanged_with_overlap_and_mixed_plays(self):
        portfolios = [((1,2,3,4), (2,3,4,5)),
                      (tuple(range(1,11)), tuple(range(8,18)), (1,2,3,4))]
        for tickets in portfolios:
            _cached_portfolio.cache_clear()
            result = _cached_portfolio(tickets, 10, 1024, 88321)
            with patch.object(native, "_lib", None):
                _cached_portfolio.cache_clear()
                reference = _cached_portfolio(tickets, 10, 1024, 88321)
            self.assertEqual(result, reference)

    def test_invalid_ticket_rejected_before_ffi(self):
        for ticket in ([0,1], [80,81], [1,1], list(range(1,12))):
            with self.assertRaises(ValueError):
                native.settle({1,2,80}, [ticket]*8)
