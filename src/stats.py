"""统计检验工具。"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import stats

from src.math_model import PICK1_HIT_PROB


@dataclass(frozen=True)
class HypothesisTest:
    trials: int
    hits: int
    observed_rate: float
    theoretical_rate: float
    p_value_vs_theory: float
    p_value_vs_50pct: float
    significantly_above_25pct: bool
    significantly_above_50pct: bool
    conclusion: str


def test_hit_rate(
    trials: int,
    hits: int,
    theoretical_rate: float = PICK1_HIT_PROB,
    target_high: float = 0.5,
) -> HypothesisTest:
    """
    对观测命中率进行假设检验。

    H0: 真实命中率 = theoretical_rate
    同时检验是否显著高于 target_high。
    """
    observed = hits / trials if trials > 0 else 0.0

    result_theory = stats.binomtest(
        hits, trials, theoretical_rate, alternative="two-sided"
    )
    result_high = stats.binomtest(hits, trials, target_high, alternative="greater")

    sig_above_theory = (
        result_theory.pvalue < 0.05 and observed > theoretical_rate
    )
    sig_above_high = result_high.pvalue < 0.05

    if sig_above_high:
        conclusion = (
            f"观测命中率 {observed:.2%} 在统计上显著高于 {target_high:.0%}，"
            "需结合样本量与理论值综合判断。"
        )
    elif observed > target_high:
        conclusion = (
            f"观测命中率 {observed:.2%} 虽高于 {target_high:.0%}，"
            f"但未达到统计显著性 (p={result_high.pvalue:.4f})，属于小样本波动。"
        )
    else:
        conclusion = (
            f"观测命中率 {observed:.2%} 接近理论预期 ({theoretical_rate:.2%})，"
            "无法拒绝公平随机假设。"
        )

    return HypothesisTest(
        trials=trials,
        hits=hits,
        observed_rate=observed,
        theoretical_rate=theoretical_rate,
        p_value_vs_theory=result_theory.pvalue,
        p_value_vs_50pct=result_high.pvalue,
        significantly_above_25pct=sig_above_theory,
        significantly_above_50pct=sig_above_high,
        conclusion=conclusion,
    )
