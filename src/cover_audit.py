"""覆盖结构审计。

预先冻结的决策规则（不按奖金回测挑参数）：
在选十单式、注间号码完全不重叠的前提下，
取期望开奖覆盖率第一次达到 75% 的最小注数。
10 个号/注、80 个号、每期 20 个开奖号，该注数恒为 6。
8 注是覆盖全部开奖号的物理下限，不能再压缩。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.fetcher import DrawRecord
from src.optimizer import _deterministic_permutation
from src.play_math import BET_COST, settle_tickets, top_prize_prob

DRAW_SIZE = 20
POOL = 80
TICKET_SIZE = 10
# 冻结规则：期望覆盖率门槛。6 注覆盖 60/80，期望 15/20 = 75%。
COVERAGE_TARGET = 0.75
FROZEN_BETS = 6


@dataclass(frozen=True)
class CoverRow:
    bets: int
    cost: float
    unique_numbers: int
    expected_draw_hits: float
    coverage_ratio: float
    jackpot_odds: float
    random_unique_mean: float
    random_draw_hits_mean: float
    unique_lift: float


def disjoint_tickets(bets: int, master_seed: int = 886688) -> list[list[int]]:
    """前 bets 注互不重叠，且与 8 注全覆盖使用同一套确定排列。"""
    if bets < 1 or bets > POOL // TICKET_SIZE:
        raise ValueError("不重叠选十注数必须在 1～8")
    shuffled = _deterministic_permutation(f"full_coverage_8:{master_seed}", POOL)
    return [sorted(shuffled[i * TICKET_SIZE : (i + 1) * TICKET_SIZE]) for i in range(bets)]


def _expected_union_draw_hits(unique_numbers: int) -> float:
    return DRAW_SIZE * unique_numbers / POOL


def _jackpot_odds(bets: int) -> float:
    p1 = top_prize_prob(10)
    p = 1.0 - (1.0 - p1) ** bets
    return 1.0 / p


def _random_overlap_baseline(
    bets: int, draws: int = 4000, seed: int = 886688
) -> tuple[float, float]:
    """同注数、允许重叠的随机票：票面去重号码数，以及对 20 个开奖号的期望覆盖。"""
    rng = np.random.default_rng(seed + bets * 17)
    unique_counts = np.empty(draws, dtype=np.int16)
    hit_counts = np.empty(draws, dtype=np.int16)
    population = np.arange(1, POOL + 1)
    for i in range(draws):
        chosen = [rng.choice(population, TICKET_SIZE, replace=False) for _ in range(bets)]
        pool = np.unique(np.concatenate(chosen))
        unique_counts[i] = pool.size
        draw = rng.choice(population, DRAW_SIZE, replace=False)
        hit_counts[i] = np.intersect1d(pool, draw).size
    return float(unique_counts.mean()), float(hit_counts.mean())


def audit_frontier(
    master_seed: int = 886688, random_draws: int = 4000
) -> list[CoverRow]:
    rows: list[CoverRow] = []
    for bets in range(1, 9):
        tickets = disjoint_tickets(bets, master_seed)
        unique = len(set().union(*[set(t) for t in tickets]))
        expected = _expected_union_draw_hits(unique)
        rand_unique, rand_hits = _random_overlap_baseline(bets, random_draws, master_seed)
        rows.append(
            CoverRow(
                bets=bets,
                cost=bets * BET_COST,
                unique_numbers=unique,
                expected_draw_hits=expected,
                coverage_ratio=expected / DRAW_SIZE,
                jackpot_odds=_jackpot_odds(bets),
                random_unique_mean=rand_unique,
                random_draw_hits_mean=rand_hits,
                unique_lift=unique - rand_unique,
            )
        )
    return rows


def frozen_recommendation(master_seed: int = 886688) -> tuple[int, list[list[int]], str]:
    """返回冻结规则下的压缩方案。号码只是确定编号，不是历史拟合结果。"""
    tickets = disjoint_tickets(FROZEN_BETS, master_seed)
    desc = (
        f"{FROZEN_BETS}注完全不重叠选十"
        f"（{FROZEN_BETS * BET_COST:.0f}元，覆盖{FROZEN_BETS * TICKET_SIZE}个号，"
        f"期望吃进每期{FROZEN_BETS * TICKET_SIZE * DRAW_SIZE / POOL:.0f}个开奖号；"
        f"8注才是覆盖全部20个开奖号的下限）"
    )
    return FROZEN_BETS, tickets, desc


def hot_pool_oos(
    records: list[DrawRecord], pool_size: int = 60, window: int = 30, start: int = 100
) -> dict[str, float]:
    """热号池在样本外的开奖覆盖，对照同规模的固定号码池。

    固定池使用 1..pool_size，与具体推荐号无关：均匀开奖下任意固定池期望相同。
    """
    fixed = set(range(1, pool_size + 1))
    hot_hits: list[int] = []
    fixed_hits: list[int] = []
    for idx in range(start, len(records)):
        counts: Counter[int] = Counter()
        for record in records[idx - window : idx]:
            counts.update(record.numbers)
        hot = {num for num, _ in counts.most_common(pool_size)}
        if len(hot) < pool_size:
            for num in range(1, POOL + 1):
                if num not in hot:
                    hot.add(num)
                if len(hot) == pool_size:
                    break
        draw = records[idx].numbers
        hot_hits.append(len(hot & draw))
        fixed_hits.append(len(fixed & draw))
    hot_arr = np.asarray(hot_hits, dtype=float)
    fixed_arr = np.asarray(fixed_hits, dtype=float)
    diff = hot_arr - fixed_arr
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    mean = float(diff.mean())
    return {
        "periods": float(len(diff)),
        "hot_mean": float(hot_arr.mean()),
        "fixed_mean": float(fixed_arr.mean()),
        "diff_mean": mean,
        "diff_se": se,
        "ci95_low": mean - 1.96 * se,
        "ci95_high": mean + 1.96 * se,
    }


def historical_prize_rate(
    records: list[DrawRecord], tickets: list[list[int]]
) -> dict[str, float]:
    """同一分区结构下的见奖率。换一组不重叠编号，分布相同，这不是选号优势。"""
    any_prize = 0
    covered = []
    prize = 0.0
    max_hits = 0
    for record in records:
        result = settle_tickets(10, record.numbers, tickets)
        if result["hit_any"]:
            any_prize += 1
        prize += result["prize_fixed"]
        max_hits = max(max_hits, result["max_hits"])
        covered.append(len(set().union(*[set(t) for t in tickets]) & record.numbers))
    n = len(records)
    return {
        "periods": float(n),
        "any_prize_rate": any_prize / n if n else 0.0,
        "mean_covered": float(np.mean(covered)) if covered else 0.0,
        "fixed_prize_sum": prize,
        "max_hits": float(max_hits),
    }
