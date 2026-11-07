"""选1～选10 方案生成：单式多注 / 复式 / 胆拖（确定性可复现）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.play_math import (
    analyze_compound,
    analyze_dantuo,
    analyze_single_multi,
    expand_compound,
    expand_dantuo,
    max_disjoint_bets,
    validate_pick_n,
)
from src.strategies import deterministic_numbers


class PlayMode(str, Enum):
    SINGLE_MULTI = "single_multi"
    COMPOUND = "compound"
    DANTUO = "dantuo"
    OPTIMIZED = "optimized"


class NumberMode(str, Enum):
    FIXED = "fixed"
    PER_ISSUE = "per_issue"


@dataclass
class PlayPlan:
    pick_n: int
    mode: PlayMode
    issue: str
    number_mode: NumberMode
    master_seed: int
    tickets: list[list[int]] = field(default_factory=list)
    compound_numbers: list[int] = field(default_factory=list)
    bankers: list[int] = field(default_factory=list)
    drags: list[int] = field(default_factory=list)
    bet_count: int = 0
    cost: float = 0.0
    top_prize_prob: float = 0.0
    top_prize_odds: float = 0.0
    strategy_name: str = ""
    rationale: str = ""

    def expanded_tickets(self) -> list[list[int]]:
        if self.mode in {PlayMode.SINGLE_MULTI, PlayMode.OPTIMIZED}:
            return self.tickets
        if self.mode == PlayMode.COMPOUND:
            return expand_compound(self.pick_n, self.compound_numbers)
        if self.mode == PlayMode.DANTUO:
            return expand_dantuo(self.pick_n, self.bankers, self.drags)
        raise ValueError(f"未知玩法: {self.mode}")

    def display_numbers(self) -> str:
        if self.mode in {PlayMode.SINGLE_MULTI, PlayMode.OPTIMIZED}:
            parts = [
                "[" + ",".join(f"{n:02d}" for n in t) + "]" for t in self.tickets
            ]
            return " ".join(parts)
        if self.mode == PlayMode.COMPOUND:
            return ",".join(f"{n:02d}" for n in self.compound_numbers)
        return (
            "胆:"
            + ",".join(f"{n:02d}" for n in self.bankers)
            + " 拖:"
            + ",".join(f"{n:02d}" for n in self.drags)
        )


def _seed_key(
    issue: str, number_mode: NumberMode, master_seed: int, tag: str
) -> str:
    if number_mode == NumberMode.FIXED:
        return f"fixed:{master_seed}:{tag}"
    return f"{issue}:{master_seed}:{tag}"


def generate_single_multi(
    pick_n: int,
    issue: str,
    bet_count: int,
    master_seed: int,
    number_mode: NumberMode = NumberMode.FIXED,
) -> PlayPlan:
    validate_pick_n(pick_n)
    limit = max_disjoint_bets(pick_n)
    if bet_count < 1 or bet_count > limit:
        raise ValueError(f"选{pick_n}单式多注建议 1～{limit} 注（不重叠）")

    key = _seed_key(issue, number_mode, master_seed, f"p{pick_n}:sm:{bet_count}")
    pool = deterministic_numbers(key, master_seed, bet_count * pick_n)
    tickets = [
        sorted(pool[i * pick_n : (i + 1) * pick_n]) for i in range(bet_count)
    ]
    analysis = analyze_single_multi(pick_n, bet_count)

    return PlayPlan(
        pick_n=pick_n,
        mode=PlayMode.SINGLE_MULTI,
        issue=issue,
        number_mode=number_mode,
        master_seed=master_seed,
        tickets=tickets,
        bet_count=analysis.bet_count,
        cost=analysis.cost,
        top_prize_prob=analysis.top_prize_prob,
        top_prize_odds=analysis.top_prize_odds,
        strategy_name=f"pick{pick_n}_single_{bet_count}",
        rationale=(
            f"选{pick_n}单式{bet_count}注不重叠，"
            f"{'守号固定' if number_mode == NumberMode.FIXED else '按期号换号'}，"
            f"头奖约 1/{analysis.top_prize_odds:,.0f}"
        ),
    )


def generate_compound(
    pick_n: int,
    issue: str,
    pool_size: int,
    master_seed: int,
    number_mode: NumberMode = NumberMode.FIXED,
) -> PlayPlan:
    validate_pick_n(pick_n)
    if pool_size < pick_n or pool_size > 40:
        raise ValueError(f"复式号码数建议 {pick_n}～40")

    key = _seed_key(issue, number_mode, master_seed, f"p{pick_n}:cp:{pool_size}")
    numbers = deterministic_numbers(key, master_seed, pool_size)
    analysis = analyze_compound(pick_n, pool_size)

    return PlayPlan(
        pick_n=pick_n,
        mode=PlayMode.COMPOUND,
        issue=issue,
        number_mode=number_mode,
        master_seed=master_seed,
        compound_numbers=numbers,
        bet_count=analysis.bet_count,
        cost=analysis.cost,
        top_prize_prob=analysis.top_prize_prob,
        top_prize_odds=analysis.top_prize_odds,
        strategy_name=f"pick{pick_n}_compound_{pool_size}",
        rationale=(
            f"选{pick_n}复式{pool_size}号={analysis.bet_count}注，"
            f"{'守号固定' if number_mode == NumberMode.FIXED else '按期号换号'}，"
            f"头奖约 1/{analysis.top_prize_odds:,.0f}"
        ),
    )


def generate_dantuo(
    pick_n: int,
    issue: str,
    banker_count: int,
    drag_count: int,
    master_seed: int,
    number_mode: NumberMode = NumberMode.FIXED,
) -> PlayPlan:
    validate_pick_n(pick_n)
    analyze_dantuo(pick_n, banker_count, drag_count)
    need = pick_n - banker_count
    key = _seed_key(
        issue,
        number_mode,
        master_seed,
        f"p{pick_n}:dt:{banker_count}:{drag_count}",
    )
    pool = deterministic_numbers(key, master_seed, banker_count + drag_count)
    bankers = sorted(pool[:banker_count])
    drags = sorted(pool[banker_count:])
    analysis = analyze_dantuo(pick_n, banker_count, drag_count)

    return PlayPlan(
        pick_n=pick_n,
        mode=PlayMode.DANTUO,
        issue=issue,
        number_mode=number_mode,
        master_seed=master_seed,
        bankers=bankers,
        drags=drags,
        bet_count=analysis.bet_count,
        cost=analysis.cost,
        top_prize_prob=analysis.top_prize_prob,
        top_prize_odds=analysis.top_prize_odds,
        strategy_name=f"pick{pick_n}_dantuo_{banker_count}b{drag_count}d",
        rationale=(
            f"选{pick_n}：{banker_count}胆{drag_count}拖={analysis.bet_count}注"
            f"（每注胆+{need}拖），"
            f"{'守号固定' if number_mode == NumberMode.FIXED else '按期号换号'}，"
            f"头奖约 1/{analysis.top_prize_odds:,.0f}"
        ),
    )


def generate_plan(
    pick_n: int,
    mode: PlayMode,
    issue: str,
    master_seed: int,
    number_mode: NumberMode = NumberMode.FIXED,
    bet_count: int = 5,
    pool_size: int | None = None,
    banker_count: int | None = None,
    drag_count: int | None = None,
) -> PlayPlan:
    """统一入口。未指定参数时使用合理默认值。"""
    if mode == PlayMode.SINGLE_MULTI:
        return generate_single_multi(
            pick_n, issue, bet_count, master_seed, number_mode
        )
    if mode == PlayMode.COMPOUND:
        size = pool_size if pool_size is not None else pick_n + 1
        return generate_compound(pick_n, issue, size, master_seed, number_mode)
    if mode == PlayMode.DANTUO:
        b = banker_count if banker_count is not None else min(2, pick_n - 1)
        need = pick_n - b
        # 默认拖码 = 补码数 + 2，控制注数（选十约 2胆10拖=45注）
        d = drag_count if drag_count is not None else need + 2
        return generate_dantuo(pick_n, issue, b, d, master_seed, number_mode)
    raise ValueError(f"未知玩法: {mode}")
