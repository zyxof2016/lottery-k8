"""快乐8 选1～选10：单式多注 / 复式 / 胆拖 组合数学与奖金结算。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from src.math_model import DRAW_COUNT, TOTAL_NUMBERS, hypergeometric_hit_prob

BET_COST = 2.0

# 各玩法固定奖金：命中个数 -> 奖金（选十中十为浮动头奖，此处记 0）
PRIZE_TABLE: dict[int, dict[int, float]] = {
    1: {1: 4.6},
    2: {2: 19.0},
    3: {3: 53.0, 2: 3.0},
    4: {4: 100.0, 3: 5.0, 2: 3.0},
    5: {5: 1000.0, 4: 21.0, 3: 3.0},
    6: {6: 3000.0, 5: 30.0, 4: 10.0, 3: 3.0},
    7: {7: 10000.0, 6: 288.0, 5: 28.0, 4: 4.0, 0: 2.0},
    8: {8: 50000.0, 7: 800.0, 6: 88.0, 5: 10.0, 4: 3.0, 0: 2.0},
    9: {9: 300000.0, 8: 2000.0, 7: 200.0, 6: 20.0, 5: 5.0, 4: 3.0, 0: 2.0},
    10: {9: 8000.0, 8: 800.0, 7: 80.0, 6: 5.0, 5: 3.0, 0: 2.0},
}


def validate_pick_n(pick_n: int) -> None:
    if pick_n not in PRIZE_TABLE:
        raise ValueError("玩法须为选1～选10")


def top_prize_hits(pick_n: int) -> int:
    """头奖所需命中个数（选N中N）。"""
    return pick_n


def top_prize_prob(pick_n: int) -> float:
    """单式选N中N概率。"""
    validate_pick_n(pick_n)
    return hypergeometric_hit_prob(pick_n, pick_n)


def compound_bet_count(pick_n: int, pool_size: int) -> int:
    """复式选 pool_size 个号，含多少注选N单式。"""
    validate_pick_n(pick_n)
    if pool_size < pick_n:
        raise ValueError(f"复式至少选 {pick_n} 个号码")
    return comb(pool_size, pick_n)


def dantuo_bet_count(pick_n: int, bankers: int, drags: int) -> int:
    """胆拖注数：胆码全入，从拖码补齐到 pick_n。"""
    validate_pick_n(pick_n)
    if pick_n < 2:
        raise ValueError("选1不支持胆拖，请用单式多注或复式")
    if bankers < 1 or bankers >= pick_n:
        raise ValueError(f"胆码数量须在 1～{pick_n - 1}")
    need = pick_n - bankers
    if drags < need:
        raise ValueError(f"拖码至少需要 {need} 个（当前 {drags}）")
    return comb(drags, need)


def compound_top_prize_prob(pick_n: int, pool_size: int) -> float:
    """复式触达选N中N：号码池命中数 >= pick_n。"""
    return sum(
        hypergeometric_hit_prob(pool_size, h)
        for h in range(pick_n, pool_size + 1)
    )


def dantuo_top_prize_prob(pick_n: int, bankers: int, drags: int) -> float:
    """胆拖触达选N中N：胆全中且拖码命中 >= need。"""
    need = pick_n - bankers
    total = comb(TOTAL_NUMBERS, DRAW_COUNT)
    outside = TOTAL_NUMBERS - bankers - drags
    prob = 0.0
    max_drag_hits = min(drags, DRAW_COUNT - bankers)
    for h in range(need, max_drag_hits + 1):
        rest = DRAW_COUNT - bankers - h
        if rest < 0 or rest > outside:
            continue
        favorable = comb(bankers, bankers) * comb(drags, h) * comb(outside, rest)
        prob += favorable / total
    return prob


def single_multi_top_prize_prob(pick_n: int, bet_count: int) -> float:
    """单式多注触达头奖（独立近似）。"""
    p = top_prize_prob(pick_n)
    if bet_count < 1:
        return 0.0
    return 1.0 - (1.0 - p) ** bet_count


def max_disjoint_bets(pick_n: int) -> int:
    """不重叠单式上限。"""
    return TOTAL_NUMBERS // pick_n


def expand_compound(pick_n: int, numbers: list[int]) -> list[list[int]]:
    return [sorted(c) for c in combinations(sorted(numbers), pick_n)]


def expand_dantuo(
    pick_n: int, bankers: list[int], drags: list[int]
) -> list[list[int]]:
    bankers = sorted(set(bankers))
    drags = sorted(set(drags))
    if set(bankers) & set(drags):
        raise ValueError("胆码与拖码不能重叠")
    need = pick_n - len(bankers)
    if need < 1:
        raise ValueError("胆码过多")
    return [sorted(bankers + list(c)) for c in combinations(drags, need)]


def settle_single_bet(
    pick_n: int, draw: set[int], ticket: list[int]
) -> tuple[int, float, bool]:
    """
    结算一注选N单式。

    返回 (命中个数, 固定奖金, 是否头奖)。
    选十中十头奖固定奖记 0，由 is_top 标记。
    """
    validate_pick_n(pick_n)
    if len(ticket) != pick_n:
        raise ValueError(f"单式须有 {pick_n} 个号码")
    hits = sum(1 for n in ticket if n in draw)
    is_top = hits == pick_n
    if pick_n == 10 and is_top:
        return hits, 0.0, True
    prize = PRIZE_TABLE[pick_n].get(hits, 0.0)
    return hits, prize, is_top


def settle_tickets(
    pick_n: int, draw: set[int], tickets: list[list[int]]
) -> dict:
    """结算一组选N单式。"""
    max_hits = 0
    top_hits = 0
    prize_fixed = 0.0
    prize_tickets = 0

    for ticket in tickets:
        hits, fixed, is_top = settle_single_bet(pick_n, draw, ticket)
        max_hits = max(max_hits, hits)
        if is_top:
            top_hits += 1
            prize_tickets += 1
        elif fixed > 0:
            prize_fixed += fixed
            prize_tickets += 1

    return {
        "max_hits": max_hits,
        "top_hits": top_hits,
        "prize_fixed": prize_fixed,
        "prize_tickets": prize_tickets,
        "hit_top": top_hits > 0,
        "hit_any": top_hits > 0 or prize_fixed > 0,
    }


def expected_fixed_prize_single(pick_n: int) -> float:
    """单式选N的期望固定奖金（不含选十浮动头奖）。"""
    total = 0.0
    for hits, prize in PRIZE_TABLE[pick_n].items():
        total += hypergeometric_hit_prob(pick_n, hits) * prize
    if pick_n == 10:
        # 头奖另计；此处仅固定奖
        pass
    else:
        # 头奖已在表中（选1-9的最高档）
        pass
    return total


@dataclass(frozen=True)
class PlayModeAnalysis:
    pick_n: int
    mode: str
    params: str
    bet_count: int
    cost: float
    top_prize_prob: float
    top_prize_odds: float
    vs_single: float
    efficiency: float


def analyze_single_multi(pick_n: int, bet_count: int) -> PlayModeAnalysis:
    p = single_multi_top_prize_prob(pick_n, bet_count)
    p1 = top_prize_prob(pick_n)
    return PlayModeAnalysis(
        pick_n=pick_n,
        mode="single_multi",
        params=f"{bet_count}注",
        bet_count=bet_count,
        cost=bet_count * BET_COST,
        top_prize_prob=p,
        top_prize_odds=1.0 / p if p > 0 else float("inf"),
        vs_single=p / p1,
        efficiency=(p / p1) / bet_count,
    )


def analyze_compound(pick_n: int, pool_size: int) -> PlayModeAnalysis:
    bets = compound_bet_count(pick_n, pool_size)
    p = compound_top_prize_prob(pick_n, pool_size)
    p1 = top_prize_prob(pick_n)
    return PlayModeAnalysis(
        pick_n=pick_n,
        mode="compound",
        params=f"{pool_size}号",
        bet_count=bets,
        cost=bets * BET_COST,
        top_prize_prob=p,
        top_prize_odds=1.0 / p if p > 0 else float("inf"),
        vs_single=p / p1,
        efficiency=(p / p1) / bets,
    )


def analyze_dantuo(pick_n: int, bankers: int, drags: int) -> PlayModeAnalysis:
    bets = dantuo_bet_count(pick_n, bankers, drags)
    p = dantuo_top_prize_prob(pick_n, bankers, drags)
    p1 = top_prize_prob(pick_n)
    return PlayModeAnalysis(
        pick_n=pick_n,
        mode="dantuo",
        params=f"{bankers}胆{drags}拖",
        bet_count=bets,
        cost=bets * BET_COST,
        top_prize_prob=p,
        top_prize_odds=1.0 / p if p > 0 else float("inf"),
        vs_single=p / p1 if p1 > 0 else 0.0,
        efficiency=(p / p1) / bets if bets > 0 else 0.0,
    )
