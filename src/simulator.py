"""蒙特卡洛模拟 — 用理论随机过程验证命中率，不拟合历史。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.math_model import DRAW_COUNT, PICK1_HIT_PROB, TOTAL_NUMBERS, pick1_hit


@dataclass(frozen=True)
class SimulationResult:
    trials: int
    hits: int
    hit_rate: float
    theoretical_rate: float
    ci_lower: float
    ci_upper: float
    exceeds_50_percent: bool


def simulate_pick1_random(
    trials: int = 100_000, seed: int | None = None
) -> SimulationResult:
    """
    模拟选1随机投注。

    每期随机生成20个开奖号码，再随机选1个号码预测，统计命中率。
    这是纯理论模拟，不涉及任何历史数据。
    """
    rng = np.random.default_rng(seed)

    hits = 0
    for _ in range(trials):
        draw = set(rng.choice(TOTAL_NUMBERS, size=DRAW_COUNT, replace=False) + 1)
        prediction = rng.integers(1, TOTAL_NUMBERS + 1)
        if pick1_hit(draw, int(prediction)):
            hits += 1

    hit_rate = hits / trials
    # Wilson score 95% 置信区间
    z = 1.96
    n = trials
    p = hit_rate
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom

    return SimulationResult(
        trials=trials,
        hits=hits,
        hit_rate=hit_rate,
        theoretical_rate=PICK1_HIT_PROB,
        ci_lower=float(center - margin),
        ci_upper=float(center + margin),
        exceeds_50_percent=hit_rate > 0.5,
    )


def minimum_trials_for_50_percent_fluke(
    target_rate: float = 0.5, alpha: float = 0.05
) -> int:
    """
    计算"偶然达到50%命中率"所需的最少期数（二项检验）。

    用于说明：短期内命中率>50%只是小样本偶然，不可持续。
    """
    from scipy.stats import binom

    for n in range(1, 1000):
        # P(命中数 >= ceil(n * target_rate)) 在 p=0.25 下
        threshold = int(np.ceil(n * target_rate))
        p_fluke = 1 - binom.cdf(threshold - 1, n, PICK1_HIT_PROB)
        if p_fluke < alpha:
            return n
    return 1000
