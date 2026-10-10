"""无前视偏差（walk-forward）回测引擎。"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.fetcher import DrawRecord
from src.math_model import pick1_hit
from src.stats import HypothesisTest, test_hit_rate
from src.strategies import Prediction, Strategy


@dataclass
class BacktestResult:
    strategy_name: str
    total_periods: int
    hits: int
    hit_rate: float
    predictions: list[Prediction] = field(default_factory=list)
    hit_issues: list[str] = field(default_factory=list)
    miss_issues: list[str] = field(default_factory=list)
    hypothesis_test: HypothesisTest | None = None


def walk_forward_backtest(
    records: list[DrawRecord],
    strategy: Strategy,
    min_history: int = 0,
) -> BacktestResult:
    """
    严格 walk-forward 回测。

    对第 i 期预测时，仅允许使用第 0..i-1 期的历史。
    诚实策略不应利用 history 做拟合；此处传入 history 是为框架完整性，
    以及支持未来扩展"仅使用历史做验证、不做预测"的场景。
    """
    if len(records) <= min_history:
        raise ValueError("历史数据不足以回测")

    hits = 0
    predictions: list[Prediction] = []
    hit_issues: list[str] = []
    miss_issues: list[str] = []

    for i in range(min_history, len(records)):
        history = records[:i]
        current = records[i]
        pred = strategy.predict(current.issue, history)
        predictions.append(pred)

        if pick1_hit(current.numbers, pred.number):
            hits += 1
            hit_issues.append(current.issue)
        else:
            miss_issues.append(current.issue)

    total = len(predictions)
    hit_rate = hits / total if total > 0 else 0.0
    hypothesis = test_hit_rate(total, hits)

    return BacktestResult(
        strategy_name=strategy.name,
        total_periods=total,
        hits=hits,
        hit_rate=hit_rate,
        predictions=predictions,
        hit_issues=hit_issues,
        miss_issues=miss_issues,
        hypothesis_test=hypothesis,
    )


def compare_strategies(
    records: list[DrawRecord],
    strategies: list[Strategy],
    min_history: int = 0,
) -> list[BacktestResult]:
    """多策略对比回测。"""
    return [
        walk_forward_backtest(records, strategy, min_history)
        for strategy in strategies
    ]
