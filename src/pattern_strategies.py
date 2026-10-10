"""基于历史规律的预测策略 — 用于严格 walk-forward 验证，非盲目相信。"""

from __future__ import annotations

from abc import abstractmethod
from collections import Counter

from src.fetcher import DrawRecord
from src.strategies import Prediction, Strategy, deterministic_number


def _tie_break(issue: str, candidates: list[int], salt: str) -> int:
    """同分候选时按期号确定性打破平局，保证可复现。"""
    ranked = sorted(
        candidates,
        key=lambda n: deterministic_number(f"{issue}:{salt}", n),
    )
    return ranked[0]


def _frequency(history: list[DrawRecord], window: int | None = None) -> Counter[int]:
    """统计历史出现频次（仅使用 window 内最近数据）。"""
    draws = history[-window:] if window else history
    counter: Counter[int] = Counter()
    for record in draws:
        counter.update(record.numbers)
    return counter


def _omission(history: list[DrawRecord]) -> dict[int, int]:
    """每个号码距上次开出的间隔期数（未出现过的视为全历史长度）。"""
    omission = {n: len(history) for n in range(1, 81)}
    for age, record in enumerate(reversed(history)):
        for num in record.numbers:
            if omission[num] == len(history):
                omission[num] = age
    return omission


class PatternStrategy(Strategy):
    """规律类策略基类，需要历史窗口。"""

    def __init__(self, window: int = 30) -> None:
        self.window = window


class HotNumberStrategy(PatternStrategy):
    """热号：近 window 期出现次数最多的号码。"""

    name = "hot_number"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        freq = _frequency(history, self.window)
        if not freq:
            number = deterministic_number(issue, 886688)
            rationale = "历史不足，回退确定性选号"
        else:
            max_count = max(freq.values())
            candidates = [n for n, c in freq.items() if c == max_count]
            number = _tie_break(issue, candidates, "hot")
            rationale = f"近{self.window}期最热号（出现{max_count}次）"
        return Prediction(issue, number, self.name, rationale)


class ColdNumberStrategy(PatternStrategy):
    """冷号：近 window 期出现次数最少的号码。"""

    name = "cold_number"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        freq = _frequency(history, self.window)
        all_nums = list(range(1, 81))
        for n in all_nums:
            freq.setdefault(n, 0)
        min_count = min(freq.values())
        candidates = [n for n, c in freq.items() if c == min_count]
        number = _tie_break(issue, candidates, "cold")
        return Prediction(
            issue,
            number,
            self.name,
            f"近{self.window}期最冷号（出现{min_count}次）",
        )


class OmissionStrategy(PatternStrategy):
    """遗漏：当前遗漏期数最长的号码（追冷）。"""

    name = "omission"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        omit = _omission(history)
        max_omit = max(omit.values())
        candidates = [n for n, v in omit.items() if v == max_omit]
        number = _tie_break(issue, candidates, "omit")
        return Prediction(
            issue,
            number,
            self.name,
            f"遗漏最长（{max_omit}期未出）",
        )


class FollowLastDrawStrategy(PatternStrategy):
    """重号：从上期开奖号码中选一个（跟热重号）。"""

    name = "follow_last"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        last = history[-1].numbers
        candidates = sorted(last)
        number = _tie_break(issue, candidates, "follow")
        return Prediction(
            issue,
            number,
            self.name,
            "从上期20个开奖号中确定性选取",
        )


class AvoidLastDrawStrategy(PatternStrategy):
    """排重：从不在上期开奖号中的号码里，选近窗最热（杀上期+追热）。"""

    name = "avoid_last_hot"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        last = history[-1].numbers
        freq = _frequency(history, self.window)
        candidates = [n for n in range(1, 81) if n not in last]
        if not candidates:
            number = deterministic_number(issue, 886688)
            rationale = "无可用候选，回退确定性选号"
        else:
            max_count = max(freq.get(n, 0) for n in candidates)
            hot = [n for n in candidates if freq.get(n, 0) == max_count]
            number = _tie_break(issue, hot, "avoid")
            rationale = f"排除上期20号后，近{self.window}期最热（{max_count}次）"
        return Prediction(issue, number, self.name, rationale)


class OddEvenBalanceStrategy(PatternStrategy):
    """
    奇偶补偿：近窗奇数偏多则选偶，反之选奇，再在其中取最热号。

    常见"规律"之一，检验均值回归假设是否有效。
    """

    name = "odd_even_balance"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        draws = history[-self.window :]
        odd_count = sum(1 for r in draws for n in r.numbers if n % 2 == 1)
        even_count = sum(1 for r in draws for n in r.numbers if n % 2 == 0)
        prefer_odd = even_count > odd_count
        freq = _frequency(history, self.window)
        pool = [n for n in range(1, 81) if (n % 2 == 1) == prefer_odd]
        max_count = max(freq.get(n, 0) for n in pool)
        candidates = [n for n in pool if freq.get(n, 0) == max_count]
        number = _tie_break(issue, candidates, "parity")
        side = "奇" if prefer_odd else "偶"
        return Prediction(
            issue,
            number,
            self.name,
            f"近{self.window}期{'偶多' if even_count > odd_count else '奇多'}，补偿选{side}号",
        )


class ZoneRotationStrategy(PatternStrategy):
    """
    区间轮动：将 1-80 分 4 区，选近窗最冷区间内的最热号。

    常见"大号小号交替"类规律的简化版。
    """

    name = "zone_rotation"

    ZONES = [(1, 20), (21, 40), (41, 60), (61, 80)]

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        freq = _frequency(history, self.window)
        zone_counts = []
        for lo, hi in self.ZONES:
            zone_counts.append(sum(freq.get(n, 0) for n in range(lo, hi + 1)))
        min_zone_count = min(zone_counts)
        cold_zones = [
            i for i, c in enumerate(zone_counts) if c == min_zone_count
        ]
        zone_idx = _tie_break(issue, cold_zones, "zone")  # type: ignore[arg-type]
        lo, hi = self.ZONES[zone_idx]
        pool = list(range(lo, hi + 1))
        max_count = max(freq.get(n, 0) for n in pool)
        candidates = [n for n in pool if freq.get(n, 0) == max_count]
        number = _tie_break(issue, candidates, "zonehot")
        return Prediction(
            issue,
            number,
            self.name,
            f"近{self.window}期最冷区间 {lo}-{hi} 内取热号",
        )


def build_pattern_strategies(window: int = 30) -> list[Strategy]:
    """构建待验证的规律策略集合。"""
    return [
        HotNumberStrategy(window),
        ColdNumberStrategy(window),
        OmissionStrategy(window),
        FollowLastDrawStrategy(window),
        AvoidLastDrawStrategy(window),
        OddEvenBalanceStrategy(window),
        ZoneRotationStrategy(window),
    ]
