"""快乐8组合数学模型 — 不依赖历史数据。"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb


TOTAL_NUMBERS = 80
DRAW_COUNT = 20
PICK1_HIT_PROB = DRAW_COUNT / TOTAL_NUMBERS  # 0.25
PICK1_BET_COST = 2.0
PICK1_WIN_PRIZE = 4.6


@dataclass(frozen=True)
class Pick1Analysis:
    """选1玩法的理论分析结果。"""

    hit_probability: float
    miss_probability: float
    expected_value: float
    break_even_hit_rate: float
    max_achievable_hit_rate: float
    can_exceed_50_percent: bool
    explanation: str


def analyze_pick1() -> Pick1Analysis:
    """
    基于组合数学分析选1玩法。

    快乐8每期从80个号码中随机开出20个，选1只需命中其中任意1个即中奖。
    在公平随机前提下，任意单个号码的命中概率恒为 C(19,19)*C(79,0)/C(80,20) = 20/80 = 25%。
    """
    hit_prob = PICK1_HIT_PROB
    miss_prob = 1.0 - hit_prob
    # 期望收益 = P(中)*奖金 - 投注成本（未中奖损失全部投注）
    expected_value = hit_prob * PICK1_WIN_PRIZE - PICK1_BET_COST
    # 盈亏平衡命中率：x * 4.6 = 2 => x ≈ 43.48%
    break_even = PICK1_BET_COST / PICK1_WIN_PRIZE

    return Pick1Analysis(
        hit_probability=hit_prob,
        miss_probability=miss_prob,
        expected_value=expected_value,
        break_even_hit_rate=break_even,
        max_achievable_hit_rate=hit_prob,
        can_exceed_50_percent=False,
        explanation=(
            "选1在公平随机开奖下，理论命中率上限为 20/80 = 25%，"
            "不可能通过任何预测算法稳定超过 50%。"
            "历史号码频率、冷热号、遗漏值等均为事后统计，"
            "不能改变未来开奖的随机性（赌徒谬误）。"
        ),
    )


def hypergeometric_hit_prob(pick_count: int, hit_required: int) -> float:
    """计算选N玩法命中恰好K个的理论概率（超几何分布）。"""
    if hit_required < 0 or hit_required > pick_count:
        return 0.0
    if hit_required > DRAW_COUNT:
        return 0.0

    total_ways = comb(TOTAL_NUMBERS, DRAW_COUNT)
    favorable = comb(pick_count, hit_required) * comb(
        TOTAL_NUMBERS - pick_count, DRAW_COUNT - hit_required
    )
    return favorable / total_ways


def pick1_hit(draw_numbers: set[int], prediction: int) -> bool:
    """判断选1预测是否命中。"""
    return prediction in draw_numbers


def coverage_miss_all_prob(pick_count: int) -> float:
    """选 pick_count 个不同号码，全部未中的概率。"""
    if pick_count < 0 or pick_count > TOTAL_NUMBERS - DRAW_COUNT:
        return 0.0
    return comb(TOTAL_NUMBERS - pick_count, DRAW_COUNT) / comb(TOTAL_NUMBERS, DRAW_COUNT)


def coverage_at_least_one_prob(pick_count: int) -> float:
    """选 pick_count 个不同号码，至少中 1 个的概率。"""
    return 1.0 - coverage_miss_all_prob(pick_count)


def coverage_expected_prize(pick_count: int) -> float:
    """k 注选1（k 个不同号）的期望奖金（含多注同时命中）。"""
    total = 0.0
    for hits in range(pick_count + 1):
        prob = hypergeometric_hit_prob(pick_count, hits)
        total += prob * hits * PICK1_WIN_PRIZE
    return total


def min_picks_for_target_rate(target_rate: float = 0.5) -> int:
    """达到目标'至少中1注'概率所需的最少号码数。"""
    for k in range(1, TOTAL_NUMBERS + 1):
        if coverage_at_least_one_prob(k) >= target_rate:
            return k
    return TOTAL_NUMBERS


@dataclass(frozen=True)
class CoveragePlan:
    """多号覆盖方案。"""

    pick_count: int
    at_least_one_prob: float
    total_cost: float
    expected_prize: float
    expected_profit: float
    meets_target: bool
    target_rate: float


def analyze_coverage(pick_count: int, target_rate: float = 0.5) -> CoveragePlan:
    """分析多号覆盖方案的成本与收益。"""
    prob = coverage_at_least_one_prob(pick_count)
    cost = pick_count * PICK1_BET_COST
    prize = coverage_expected_prize(pick_count)
    return CoveragePlan(
        pick_count=pick_count,
        at_least_one_prob=prob,
        total_cost=cost,
        expected_prize=prize,
        expected_profit=prize - cost,
        meets_target=prob >= target_rate,
        target_rate=target_rate,
    )


def coverage_hit(draw_numbers: set[int], predictions: list[int]) -> bool:
    """多号覆盖：任意一个命中即算成功。"""
    return any(n in draw_numbers for n in predictions)
