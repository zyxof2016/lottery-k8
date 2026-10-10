"""预测策略 — 仅包含不依赖历史拟合的诚实策略。"""

from __future__ import annotations

import hashlib
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.fetcher import DrawRecord


@dataclass
class Prediction:
    issue: str
    number: int
    strategy_name: str
    rationale: str


class Strategy(ABC):
    """预测策略基类。策略在预测时不得访问当期及未来开奖结果。"""

    name: str

    @abstractmethod
    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        """
        生成选1预测。

        history: 该期开奖之前的历史记录（walk-forward 回测时传入）。
        诚实策略不应利用 history 做频率/冷热/遗漏等拟合。
        """


def deterministic_number(issue: str, master_seed: int) -> int:
    """
    由期号 + 主种子确定性映射到 1-80。

    同一期号、同一种子，无论何时计算都得到相同号码，便于复现验证。
    不使用历史开奖数据。
    """
    digest = hashlib.sha256(f"{master_seed}:{issue}".encode()).hexdigest()
    return int(digest, 16) % 80 + 1


def deterministic_numbers(issue: str, master_seed: int, count: int) -> list[int]:
    """
    确定性生成 count 个不重复号码（用于多号覆盖）。

    通过 SHA256(seed:issue:index) 依次映射，跳过重复，保证可复现。
    """
    if count < 1 or count > 80:
        raise ValueError("号码数量必须在 1-80 之间")

    numbers: list[int] = []
    index = 0
    while len(numbers) < count:
        digest = hashlib.sha256(f"{master_seed}:{issue}:{index}".encode()).hexdigest()
        candidate = int(digest, 16) % 80 + 1
        if candidate not in numbers:
            numbers.append(candidate)
        index += 1
    return sorted(numbers)


class DeterministicIssueStrategy(Strategy):
    """
    按期号确定性选号（默认预测策略）。

    号码由 SHA256(主种子:期号) 映射得到，保证：
    - 同一期号结果固定，可重复验证
    - 不同期号号码不同，长期分布仍接近均匀
    - 不读取历史开奖做拟合
    """

    name = "deterministic_issue"

    def __init__(self, master_seed: int) -> None:
        self.master_seed = master_seed

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        number = deterministic_number(issue, self.master_seed)
        return Prediction(
            issue=issue,
            number=number,
            strategy_name=self.name,
            rationale=(
                f"由主种子 {self.master_seed} 与期号 {issue} 确定性生成，"
                "不利用历史开奖，同一期号结果始终相同。"
            ),
        )


class SecureRandomStrategy(Strategy):
    """
    密码学安全随机选号（仅用于蒙特卡洛/对照回测）。

    每次调用结果不同，不适合作为可跟踪验证的日常预测策略。
    """

    name = "secure_random"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        number = secrets.randbelow(80) + 1
        return Prediction(
            issue=issue,
            number=number,
            strategy_name=self.name,
            rationale="均匀随机选号，每次结果不同，仅作对照。",
        )

class FixedNumberStrategy(Strategy):
    """固定号码策略（对照组，验证'死守一号'不会提高命中率）。"""

    name = "fixed_number"

    def __init__(self, number: int = 42) -> None:
        if not 1 <= number <= 80:
            raise ValueError("号码必须在 1-80 之间")
        self.number = number

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        return Prediction(
            issue=issue,
            number=self.number,
            strategy_name=self.name,
            rationale=f"固定选号 {self.number}，作为基准对照组。",
        )


class SystematicRotationStrategy(Strategy):
    """
    系统性轮转策略（对照组）。

    按 1→80 循环选号，不使用历史数据。
    用于验证"有规律地换号"也不会提高命中率。
    """

    name = "systematic_rotation"

    def predict(self, issue: str, history: list[DrawRecord]) -> Prediction:
        index = len(history) % 80
        number = index + 1
        return Prediction(
            issue=issue,
            number=number,
            strategy_name=self.name,
            rationale="按期号序号轮转 1-80，不参考历史开奖分布。",
        )


DEFAULT_STRATEGIES: list[Strategy] = [
    DeterministicIssueStrategy(master_seed=886688),
    FixedNumberStrategy(42),
    SystematicRotationStrategy(),
    SecureRandomStrategy(),
]