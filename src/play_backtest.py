"""选1～选10 玩法 walk-forward 回测。"""

from __future__ import annotations

from dataclasses import dataclass

from src.fetcher import DrawRecord
from src.play_math import settle_tickets
from src.play_plans import NumberMode, PlayMode, generate_plan


@dataclass
class PlayBacktestResult:
    pick_n: int
    mode: str
    strategy_name: str
    params: str
    total_periods: int
    bet_count: int
    cost_per_period: float
    total_cost: float
    total_fixed_prize: float
    top_periods: int
    any_prize_periods: int
    max_hits_best: int
    any_prize_rate: float
    top_rate: float
    theoretical_top: float
    avg_max_hits: float
    net_fixed: float
    compound_review: dict | None = None


def walk_forward_play(
    records: list[DrawRecord],
    pick_n: int,
    mode: PlayMode,
    master_seed: int = 886688,
    number_mode: NumberMode = NumberMode.FIXED,
    bet_count: int = 5,
    pool_size: int | None = None,
    banker_count: int | None = None,
    drag_count: int | None = None,
) -> PlayBacktestResult:
    top_periods = 0
    any_prize = 0
    total_fixed = 0.0
    max_hits_best = 0
    max_hits_sum = 0
    cost_per = 0.0
    bets = 0
    strategy_name = ""
    params = ""
    theory = 0.0
    compound_rows = []

    for record in records:
        plan = generate_plan(
            pick_n=pick_n,
            mode=mode,
            issue=record.issue,
            master_seed=master_seed,
            number_mode=number_mode,
            bet_count=bet_count,
            pool_size=pool_size,
            banker_count=banker_count,
            drag_count=drag_count,
        )
        if mode == PlayMode.COMPOUND:
            from src.compound_profile import outcome
            hits = len(set(plan.compound_numbers) & record.numbers)
            row = outcome(pick_n, len(plan.compound_numbers), hits, record.issue)
            compound_rows.append(row)
            result = {'max_hits': min(pick_n, hits), 'prize_fixed': row['fixed_prize'],
                      'hit_top': row['top_prize'], 'hit_any': row['any_prize']}
        else:
            result = settle_tickets(pick_n, record.numbers, plan.expanded_tickets(), issue=record.issue)

        cost_per = plan.cost
        bets = plan.bet_count
        strategy_name = plan.strategy_name
        theory = plan.top_prize_prob
        if mode == PlayMode.SINGLE_MULTI:
            params = f"{bet_count}注"
        elif mode == PlayMode.COMPOUND:
            params = f"{plan.compound_numbers and len(plan.compound_numbers)}号"
        else:
            params = f"{len(plan.bankers)}胆{len(plan.drags)}拖"

        max_hits_sum += result["max_hits"]
        max_hits_best = max(max_hits_best, result["max_hits"])
        total_fixed += result["prize_fixed"]
        if result["hit_top"]:
            top_periods += 1
            any_prize += 1
        elif result["hit_any"]:
            any_prize += 1

    n = len(records)
    total_cost = cost_per * n
    compound_review = None
    if compound_rows:
        from src.compound_profile import profile, summarize_outcomes
        issues = [r.issue for r in records]
        compound_review = {
            'full': summarize_outcomes(compound_rows, issues, cost_per),
            'recent120': summarize_outcomes(compound_rows[-120:], issues[-120:], cost_per),
            'theoretical': profile(pick_n, len(plan.compound_numbers), issues[-1]),
            'number_mode': number_mode.value,
            'scope': 'descriptive_historical_replay_not_actual_published_results'}
    return PlayBacktestResult(
        pick_n=pick_n,
        mode=mode.value,
        strategy_name=strategy_name,
        params=params,
        total_periods=n,
        bet_count=bets,
        cost_per_period=cost_per,
        total_cost=total_cost,
        total_fixed_prize=total_fixed,
        top_periods=top_periods,
        any_prize_periods=any_prize,
        max_hits_best=max_hits_best,
        any_prize_rate=any_prize / n if n else 0.0,
        top_rate=top_periods / n if n else 0.0,
        theoretical_top=theory,
        avg_max_hits=max_hits_sum / n if n else 0.0,
        net_fixed=total_fixed - total_cost,
        compound_review=compound_review,
    )
