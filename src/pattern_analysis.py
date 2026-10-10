"""历史数据规律存在性检验。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import stats

from src.fetcher import DrawRecord
from src.math_model import DRAW_COUNT, TOTAL_NUMBERS


@dataclass(frozen=True)
class UniformityTest:
    """号码出现频率均匀性检验。"""

    total_draws: int
    expected_per_number: float
    chi2_statistic: float
    p_value: float
    is_uniform: bool
    conclusion: str


@dataclass(frozen=True)
class SerialCorrelationTest:
    """相邻期开奖号码重叠度检验。"""

    total_pairs: int
    mean_overlap: float
    theoretical_overlap: float
    conclusion: str


def test_number_uniformity(records: list[DrawRecord]) -> UniformityTest:
    """
    卡方检验：80 个号码的出现频率是否均匀。

    H0: 每个号码被摇出的概率相同。
    """
    counter: Counter[int] = Counter()
    for r in records:
        counter.update(r.numbers)

    observed = np.array([counter.get(n, 0) for n in range(1, TOTAL_NUMBERS + 1)])
    expected = len(records) * DRAW_COUNT / TOTAL_NUMBERS
    chi2, p_value = stats.chisquare(observed, f_exp=expected)

    is_uniform = p_value >= 0.05
    if is_uniform:
        conclusion = (
            f"号码分布与均匀假设一致 (p={p_value:.4f})，"
            "历史频率差异不足以作为预测依据。"
        )
    else:
        conclusion = (
            f"号码分布偏离均匀 (p={p_value:.4f})，"
            "但偏离幅度极小，walk-forward 回测才能判断是否有预测价值。"
        )

    return UniformityTest(
        total_draws=len(records),
        expected_per_number=expected,
        chi2_statistic=float(chi2),
        p_value=float(p_value),
        is_uniform=is_uniform,
        conclusion=conclusion,
    )


def test_serial_overlap(records: list[DrawRecord]) -> SerialCorrelationTest:
    """
    检验相邻两期开奖号码重叠个数是否异常。

    理论期望重叠数 = 20 * 20 / 80 = 5。
    """
    if len(records) < 2:
        return SerialCorrelationTest(0, 0.0, 5.0, "数据不足")

    overlaps = []
    for i in range(1, len(records)):
        overlap = len(records[i].numbers & records[i - 1].numbers)
        overlaps.append(overlap)

    mean_overlap = float(np.mean(overlaps))
    theoretical = DRAW_COUNT * DRAW_COUNT / TOTAL_NUMBERS  # 5.0

    if abs(mean_overlap - theoretical) < 0.15:
        conclusion = (
            f"相邻期平均重叠 {mean_overlap:.2f} 个，接近期望 {theoretical:.1f}，"
            "上期开奖号对下期无显著预测力。"
        )
    else:
        conclusion = (
            f"相邻期平均重叠 {mean_overlap:.2f} 个，偏离期望 {theoretical:.1f}，"
            "需结合 follow_last 策略回测判断。"
        )

    return SerialCorrelationTest(
        total_pairs=len(overlaps),
        mean_overlap=mean_overlap,
        theoretical_overlap=theoretical,
        conclusion=conclusion,
    )
