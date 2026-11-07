"""投注结构数学优化器 — 基于覆盖理论与风险分散，不使用历史拟合。"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from src.fetcher import DrawRecord
from src.math_model import DRAW_COUNT, TOTAL_NUMBERS, hypergeometric_hit_prob
from src.play_math import (
    BET_COST,
    expand_compound,
    settle_tickets,
    top_prize_prob,
)
from src.strategies import deterministic_numbers


@dataclass
class OptimizationComparison:
    budget: float
    # 复式方案指标
    compound_name: str
    compound_pool: int
    compound_bets: int
    compound_cost: float
    compound_jackpot_odds: float
    compound_any_prize_prob: float
    compound_numbers_covered: int
    # 优化分散单式方案指标
    optimized_name: str
    optimized_bets: int
    optimized_cost: float
    optimized_jackpot_odds: float
    optimized_any_prize_prob: float
    optimized_numbers_covered: int
    # 提升幅度
    jackpot_boost_pct: float  # 头奖概率提升百分比
    any_prize_boost_pct: float  # 任意奖概率提升百分比


def evaluate_structure_comparison(budget: float = 22.0, master_seed: int = 886688) -> OptimizationComparison:
    """
    对比同等预算下：复式 vs 分散单式 的数学特征。

    选十复式11号（22元） vs 选十单式11注（22元）：
    复式将11注捆绑在11个号内，重叠率高达90.9%；
    分散单式将11注分布于50~80个号，提供更多独立冲击头奖与中奖的机会。
    """
    p1 = top_prize_prob(10)  # 1 / 8,911,711

    # 复式11
    p_comp_jackpot = hypergeometric_hit_prob(11, 10) + hypergeometric_hit_prob(11, 11)
    # 复式11全未中只在总体命中2/3/4时发生（因为0/1能中0奖，>=5能中5奖）
    p_comp_miss = sum(hypergeometric_hit_prob(11, h) for h in [2, 3, 4])
    p_comp_any = 1.0 - p_comp_miss

    # 分散单式11注
    bets = int(budget // BET_COST)
    from src.probability import portfolio_probabilities
    if bets != 11:
        raise ValueError("当前结构比较使用22元固定预算")
    _, actual_tickets, _ = generate_optimized_portfolio("fixed", master_seed, "disjoint_11")
    probabilities = portfolio_probabilities(actual_tickets)
    p_single_jackpot = probabilities["top_prize"]["value"]
    p_single_win_one = sum(
        hypergeometric_hit_prob(10, h) for h in [10, 9, 8, 7, 6, 5, 0]
    )
    p_single_any = probabilities["any_prize"]["value"]

    jackpot_boost = (p_single_jackpot - p_comp_jackpot) / p_comp_jackpot
    any_boost = (p_single_any - p_comp_any) / p_comp_any

    return OptimizationComparison(
        budget=budget,
        compound_name="选十复式11号",
        compound_pool=11,
        compound_bets=11,
        compound_cost=22.0,
        compound_jackpot_odds=1.0 / p_comp_jackpot,
        compound_any_prize_prob=p_comp_any,
        compound_numbers_covered=11,
        optimized_name=f"选十分散单式{bets}注",
        optimized_bets=bets,
        optimized_cost=bets * BET_COST,
        optimized_jackpot_odds=1.0 / p_single_jackpot,
        optimized_any_prize_prob=p_single_any,
        optimized_numbers_covered=min(bets * 10, TOTAL_NUMBERS),
        jackpot_boost_pct=jackpot_boost,
        any_prize_boost_pct=any_boost,
    )


def _deterministic_permutation(seed_str: str, n: int = 80) -> list[int]:
    """确定性全排列，使各注号码在全盘自然均匀分布，不出现1-10连号块。"""
    seed_int = int(hashlib.sha256(seed_str.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    items = list(range(1, n + 1))
    rng.shuffle(items)
    return items


def generate_optimized_portfolio(
    issue: str,
    master_seed: int = 886688,
    mode: str = "disjoint_11",
    *, per_issue: bool = False,
) -> tuple[str, list[list[int]], str]:
    """
    生成数学优化后的号码组合。

    - disjoint_11: 11注低重叠单式（22元，概率按票组计算）
    - full_coverage_8: 8注完全不重叠单式（16元，全盘80个号码100%无死角覆盖）
    - barbell_hedge: 杠铃对冲（5注选十冲头奖10元 + 3注选四稳回血6元 = 16元）
    """
    seed_tag = f"{master_seed}:{issue}" if per_issue else str(master_seed)
    if mode == 'compound11_return':
        from src.compound11 import return_tickets
        from src.play_plans import NumberMode, generate_compound
        # Use the exact original compound pool: only ticket multiplicities change.
        pool = generate_compound(10, issue, 11, master_seed,
            NumberMode.PER_ISSUE if per_issue else NumberMode.FIXED).compound_numbers
        order = _deterministic_permutation(f'compound11_return:{seed_tag}', 11)
        tickets = return_tickets([pool[i-1] for i in order])
        return mode, tickets, '11号池回本组票：选十1注8倍＋3注各1倍，22元；4种单式，头奖触达下降，期望奖金不增加'
    if mode in {"full_coverage_8", "disjoint_6", "disjoint_5"}:
        bets = {"disjoint_5": 5, "disjoint_6": 6, "full_coverage_8": 8}[mode]
        key = f"full_coverage_8:{seed_tag}"
        shuffled = _deterministic_permutation(key, 80)
        tickets = [sorted(shuffled[i * 10 : (i + 1) * 10]) for i in range(bets)]
        if mode == "full_coverage_8":
            desc = "8注完全不重叠选十（16元，100%覆盖全盘80个号码）"
        elif mode == "disjoint_6":
            desc = "6注完全不重叠选十（12元，覆盖60个号，期望吃进15/20个开奖号）"
        else:
            desc = "5注完全不重叠选十（10元，覆盖50个号，期望吃进12.5/20个开奖号）"
        return mode, tickets, desc

    if mode == "barbell_hedge":
        # 5注选十 + 3注选四
        key10 = f"barbell_10:{seed_tag}"
        shuffled = _deterministic_permutation(key10, 80)
        tickets10 = [sorted(shuffled[i * 10 : (i + 1) * 10]) for i in range(5)]
        shuffled4 = _deterministic_permutation(f"barbell_4:{seed_tag}", 80)
        tickets4 = [sorted(shuffled4[i * 4 : (i + 1) * 4]) for i in range(3)]
        desc = "杠铃策略：5注选十冲击千万头奖(10元) + 3注选四(6元)"
        return "barbell_hedge", tickets10 + tickets4, desc

    # 默认 disjoint_11
    key80 = f"full_coverage_8:{seed_tag}"
    shuffled = _deterministic_permutation(key80, 80)
    tickets = [sorted(shuffled[i * 10 : (i + 1) * 10]) for i in range(8)]
    key_extra = f"disjoint_extra_3:{seed_tag}"
    shuffled_extra = _deterministic_permutation(key_extra, 80)
    for i in range(3):
        tickets.append(sorted(shuffled_extra[i * 10 : (i + 1) * 10]))
    desc = "11注分散选十单式（22元）；概率按实际票组计算，任意奖使用均匀开奖模拟估计"
    return "disjoint_11", tickets, desc


def backtest_optimization_strategies(
    records: list[DrawRecord], master_seed: int = 886688
) -> dict[str, dict]:
    """对历史开奖实测对比：复式11号 vs 8注全盘覆盖 vs 11注分散单式。"""
    comp_nums = deterministic_numbers("fixed_comp11", master_seed, 11)
    comp_tickets = expand_compound(10, comp_nums)

    _, tickets8, _ = generate_optimized_portfolio(
        "fixed", master_seed, "full_coverage_8"
    )
    _, tickets11, _ = generate_optimized_portfolio(
        "fixed", master_seed, "disjoint_11"
    )

    strategies = {
        "选十复式11号 (22元)": (comp_tickets, 22.0),
        "8注全盘不重叠覆盖 (16元)": (tickets8, 16.0),
        "11注分散选十单式 (22元)": (tickets11, 22.0),
    }

    results = {}
    n = len(records)
    for name, (tickets, cost_per) in strategies.items():
        any_prize_count = 0
        top_count = 0
        max_hits = 0
        fixed_sum = 0.0
        for r in records:
            res = settle_tickets(10, r.numbers, tickets, issue=r.issue)
            if res["hit_any"]:
                any_prize_count += 1
            if res["hit_top"]:
                top_count += 1
            max_hits = max(max_hits, res["max_hits"])
            fixed_sum += res["prize_fixed"]

        results[name] = {
            "periods": n,
            "first_issue": records[0].issue if records else None,
            "last_issue": records[-1].issue if records else None,
            "scope": "历史描述性回放，策略未经该历史独立验证",
            "cost_per": cost_per,
            "total_cost": cost_per * n,
            "any_prize_count": any_prize_count,
            "any_prize_rate": any_prize_count / n if n else 0.0,
            "top_count": top_count,
            "max_hits": max_hits,
            "fixed_prize_sum": fixed_sum,
        }

    return results
