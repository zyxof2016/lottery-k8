"""快乐8组合数学模型 — 不依赖历史数据。"""

from __future__ import annotations

from math import comb


TOTAL_NUMBERS = 80
DRAW_COUNT = 20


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

