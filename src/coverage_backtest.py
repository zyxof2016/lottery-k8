"""多号覆盖策略回测。"""

from __future__ import annotations

from dataclasses import dataclass

from src.fetcher import DrawRecord
from src.math_model import coverage_at_least_one_prob, coverage_hit
from src.stats import HypothesisTest, test_hit_rate
from src.strategies import deterministic_numbers


@dataclass
class CoverageBacktestResult:
    pick_count: int
    total_periods: int
    hits: int
    hit_rate: float
    theoretical_rate: float
    hypothesis_test: HypothesisTest | None = None


def walk_forward_coverage_backtest(
    records: list[DrawRecord],
    pick_count: int,
    master_seed: int = 886688,
) -> CoverageBacktestResult:
    """多号覆盖 walk-forward 回测：每期至少中 1 注即算命中。"""
    hits = 0
    for record in records:
        numbers = deterministic_numbers(record.issue, master_seed, pick_count)
        if coverage_hit(record.numbers, numbers):
            hits += 1

    total = len(records)
    hit_rate = hits / total if total > 0 else 0.0
    theory = coverage_at_least_one_prob(pick_count)

    return CoverageBacktestResult(
        pick_count=pick_count,
        total_periods=total,
        hits=hits,
        hit_rate=hit_rate,
        theoretical_rate=theory,
        hypothesis_test=(
            test_hit_rate(total, hits, theoretical_rate=theory, target_high=0.5)
            if total > 0
            else None
        ),
    )
