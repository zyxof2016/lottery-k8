"""所有会影响研究结果的参数集中在可冻结配置中。"""
from dataclasses import asdict, dataclass
from math import comb


@dataclass(frozen=True)
class ResearchConfig:
    seed: int = 886688
    warmup: int = 100
    feature_window: int = 30
    weight_window: int = 120
    refit_interval: int = 20
    weight_shrinkage: float = 0.75
    top_k: int = 30
    rescue_slots: int = 3
    pick_n: int = 10
    tickets: int = 5
    evidence_weight: float = 0.5
    random_repeats: int = 64
    bootstrap_repeats: int = 4999
    block_length: int = 20
    stability_blocks: int = 4
    primary_variant: str = "fusion_adaptive"
    perturbation: float = 0.1
    sensitivity_block_lengths: tuple = (10, 20, 40)
    minimum_expected_prize_tail_events: int = 20

    def __post_init__(self):
        integer_fields = ("seed", "warmup", "feature_window", "weight_window", "refit_interval",
                          "top_k", "rescue_slots", "pick_n", "tickets", "random_repeats",
                          "bootstrap_repeats", "block_length", "stability_blocks", "minimum_expected_prize_tail_events")
        if any(type(getattr(self, key)) is not int for key in integer_fields):
            raise ValueError("计数与种子必须为整数")
        if not 1 <= self.pick_n <= 10 or not self.pick_n <= self.top_k <= 80:
            raise ValueError("须满足 1 <= pick_n <= 10，pick_n <= top_k <= 80")
        if not 1 <= self.tickets <= 80 or comb(self.top_k, self.pick_n) < self.tickets:
            raise ValueError("候选池无法构成指定数量的不重复票组")
        if not 0 <= self.rescue_slots < self.top_k:
            raise ValueError("救援名额须小于候选池大小")
        if min(self.feature_window, self.weight_window, self.refit_interval,
               self.block_length, self.stability_blocks) < 1 or self.warmup < self.feature_window:
            raise ValueError("窗口须为正数，warmup不能小于feature_window")
        if not 0 <= self.weight_shrinkage <= 1 or not 0 <= self.evidence_weight <= 1:
            raise ValueError("收缩系数和证据权重须在0～1之间")
        if not 0 <= self.perturbation < 1 or any(type(x) is not int or x < 1 for x in self.sensitivity_block_lengths):
            raise ValueError("扰动须在[0,1)，敏感性块长须为正整数")
        if self.minimum_expected_prize_tail_events < 20:
            raise ValueError("固定奖金尾部的预期事件门槛不得低于20")
        if not 8 <= self.random_repeats <= 1024 or not 199 <= self.bootstrap_repeats <= 10_000:
            raise ValueError("随机重复须为8～1024，bootstrap须为199～10000")

    def to_dict(self):
        return asdict(self)
