"""快乐8 选1～选10：单式多注 / 复式 / 胆拖 组合数学与奖金结算。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from src.math_model import DRAW_COUNT, TOTAL_NUMBERS, hypergeometric_hit_prob
from src.prizes import CURRENT, fixed_table, floating_plays

BET_COST = 2.0
MAX_EXPANDED_BETS = 10_000

# 各玩法固定奖金：命中个数 -> 奖金（选十中十为浮动头奖，此处记 0）
PRIZE_TABLE = CURRENT  # Current-rule compatibility alias; historical calls must pass issue.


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
    if pool_size < pick_n or pool_size > TOTAL_NUMBERS:
        raise ValueError(f"复式至少选 {pick_n} 个号码")
    count = comb(pool_size, pick_n)
    if count > MAX_EXPANDED_BETS:
        raise ValueError(f"组合注数 {count:,} 超过上限 {MAX_EXPANDED_BETS:,}")
    return count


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
    if bankers + drags > TOTAL_NUMBERS:
        raise ValueError("胆拖号码总数不能超过80")
    count = comb(drags, need)
    if count > MAX_EXPANDED_BETS:
        raise ValueError(f"组合注数 {count:,} 超过上限 {MAX_EXPANDED_BETS:,}")
    return count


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


def single_multi_top_prize_prob(pick_n: int, bet_count: int, tickets=None) -> float:
    """Actual-ticket inclusion/exclusion; count-only calls mean disjoint tickets."""
    from src.probability import portfolio_top
    validate_pick_n(pick_n)
    if bet_count < 1:
        return 0.0
    if tickets is None:
        if bet_count * pick_n > 80:
            raise ValueError("重叠票组必须提供实际号码，不能从注数推算概率")
        tickets = [list(range(i * pick_n + 1, (i + 1) * pick_n + 1)) for i in range(bet_count)]
    return portfolio_top(tickets)["value"]


def max_disjoint_bets(pick_n: int) -> int:
    """不重叠单式上限。"""
    return TOTAL_NUMBERS // pick_n


def expand_compound(pick_n: int, numbers: list[int]) -> list[list[int]]:
    compound_bet_count(pick_n, len(numbers))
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
    dantuo_bet_count(pick_n, len(bankers), len(drags))
    return [sorted(bankers + list(c)) for c in combinations(drags, need)]


def settle_single_bet(
    pick_n: int, draw: set[int], ticket: list[int], *, issue: str | None = None
) -> tuple[int, float, bool]:
    """
    结算一注选N单式。

    返回 (命中个数, 固定奖金, 是否头奖)。
    该期规则下的浮动头奖固定奖记0，由 is_top 标记。
    """
    validate_pick_n(pick_n)
    if len(ticket) != pick_n:
        raise ValueError(f"单式须有 {pick_n} 个号码")
    if len(set(ticket)) != pick_n or any(n < 1 or n > 80 for n in ticket):
        raise ValueError("单式号码必须为1～80内不重复整数")
    hits = sum(1 for n in ticket if n in draw)
    is_top = hits == pick_n
    if pick_n in floating_plays(issue) and is_top:
        return hits, 0.0, True
    prize = fixed_table(issue)[pick_n].get(hits, 0.0)
    return hits, prize, is_top


def settle_tickets(
    pick_n: int, draw: set[int], tickets: list[list[int]], *, mixed: bool = False, issue: str | None = None
) -> dict:
    """结算一组选N单式。"""
    from src import native
    if native.available() and len(tickets) >= 8:
        validate_pick_n(pick_n)
        if not mixed and any(len(t) != pick_n for t in tickets):
            raise ValueError(f"单式须有 {pick_n} 个号码")
        return native.settle(draw, tickets, issue=issue)
    max_hits = 0
    top_hits = 0
    prize_fixed = 0.0
    prize_tickets = 0
    floating_hits = 0

    for ticket in tickets:
        n = len(ticket) if mixed else pick_n
        hits, fixed, is_top = settle_single_bet(n, draw, ticket, issue=issue)
        max_hits = max(max_hits, hits)
        prize_fixed += fixed
        floating_hits += int(is_top and n in floating_plays(issue))
        if is_top:
            top_hits += 1
            prize_tickets += 1
        elif fixed > 0:
            prize_tickets += 1

    return {
        "max_hits": max_hits,
        "top_hits": top_hits,
        "prize_fixed": prize_fixed,
        "prize_tickets": prize_tickets,
        "hit_top": top_hits > 0,
        "hit_any": top_hits > 0 or prize_fixed > 0,
        "floating_top_hits": floating_hits,
    }


def expected_fixed_prize_single(pick_n: int, issue: str | None = None) -> float:
    """该期基础固定奖期望；不含浮动奖、额外派奖和限赔调整。"""
    validate_pick_n(pick_n)
    total = 0.0
    for hits, prize in fixed_table(issue)[pick_n].items():
        total += hypergeometric_hit_prob(pick_n, hits) * prize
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
