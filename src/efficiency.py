"""Versioned coverage objectives. Ticket selection never accepts draw outcomes.

This changes exposure, not number prediction. The original controlled ablations
stay intact. All alternatives are fixed before replay; no historical champion
is selected for publication.
"""
import math

from src.research.scoring import seeded_rng

BUDGETS = (2, 3, 4, 5)


def partition_cover(numbers, pick_n=10):
    """Fewest homogeneous bets preserving exactly this union (ceil(U/pick_n)).

    Snake allocation spreads rank positions over bets. Only an incomplete final
    capacity needs repeats. It does not optimize or guarantee per-ticket prizes.
    """
    numbers = list(numbers)
    if (type(pick_n) is not int or not 1 <= pick_n <= 10 or len(numbers) < pick_n
            or len(numbers) != len(set(numbers))
            or any(type(n) is not int or not 1 <= n <= 80 for n in numbers)):
        raise ValueError("覆盖池须为不重复的1～80号码，且不少于每注号码数")
    count = math.ceil(len(numbers) / pick_n)
    tickets = [[] for _ in range(count)]
    for offset, number in enumerate(numbers):
        rank, column = divmod(offset, count)
        tickets[column if rank % 2 == 0 else count - 1 - column].append(number)
    for ticket in tickets:
        for number in numbers:
            if len(ticket) == pick_n:
                break
            if number not in ticket:
                ticket.append(number)
    return [sorted(t) for t in tickets]


def efficiency_plans(forecast, seed, version=1):
    """Additive versioned profiles selected solely from a pre-draw forecast."""
    base = forecast['variants']['fusion_adaptive']
    ranking = base['fusion_ranking']
    union = set(n for t in base['tickets'] for n in t)
    compact = [n for n in ranking if n in union]
    pick_n = len(base['tickets'][0])
    plans = {'efficiency:compact': {
        'tickets': partition_cover(compact, pick_n), 'basis': 'same_union',
        'parent_strategy': 'fusion_adaptive', 'ranking': ranking,
        'rationale': '保留原融合票组的全部不同号码，以最少同玩法注数重组；逐注奖金可能改变。'}}
    uniform = seeded_rng(seed, forecast['issue'], 'efficiency_v1_uniform').permutation(80) + 1
    for budget in BUDGETS:
        for basis, order in (('model', ranking), ('uniform', uniform.tolist())):
            pool = order[:budget * 10]
            plans[f'efficiency:{basis}:{budget}'] = {
                'tickets': partition_cover(pool), 'basis': basis,
                'parent_strategy': 'fusion_adaptive' if basis == 'model' else None,
                'ranking': ranking if basis == 'model' else None,
                'rationale': (f'{budget}注选十，不重复覆盖{budget * 10}个号码；'
                    + ('按开奖前融合排名取号，未证明预测优势。' if basis == 'model'
                       else '按期确定性均匀洗牌取号，作为相同预算对照。'))}
    if version not in (1,2,3,4):
        raise ValueError('未知效率方案版本')
    if version >= 2:
        for budget in BUDGETS:
            plans[f'efficiency:small_prize:{budget}']={
                'tickets':partition_cover(uniform[:budget*4].tolist(),4),
                'basis':'uniform_small_prize','parent_strategy':None,'ranking':None,
                'objective':'any_prize_with_fixed_budget',
                'rationale':f'{budget}注不重叠选四，预算{budget*2}元，侧重至少一注见小奖；覆盖范围较选十小，中奖不代表回本，无选号预测优势。'}
    if version >= 3:
        from src.concentration import pair_wheel
        for basis, order in (('model', ranking), ('uniform', uniform.tolist())):
            plans[f'efficiency:wheel4:{basis}'] = {
                'tickets': pair_wheel(order[:6]), 'basis': basis,
                'parent_strategy': 'fusion_adaptive' if basis == 'model' else None,
                'ranking': ranking if basis == 'model' else None,
                'objective': 'fixed_break_even_with_fixed_budget',
                'rationale': '3注轮转选四，6元预算覆盖6号，每号出现2次。相较3注不重叠选四，均匀开奖下固定奖回本率更高，但至少一注中奖率更低、漏号更多；平均固定奖金不变，不能保证中奖或盈利。'}
    if version>=4:
        from src.pool_cover import pool_plan
        for budget in BUDGETS:
            plans[f'efficiency:uniform:{budget}']['ranking']=uniform.tolist()
        # 20/30/40/50 already exist as efficiency:model|uniform:2..5.
        for size in (25,35,60,70):
            for basis in ('model','uniform'):
                plans[f'efficiency:pool:{basis}:{size}']=pool_plan(forecast,seed,size,basis)
    for plan in plans.values():
        plan.setdefault('objective','unique_number_coverage')
        plan.update(version=version, number_mode='per_issue',
                    score_kind='rank_evidence_not_probability', seed=seed)
    return plans


def compact_preview(tickets, draw_numbers=None, *, issue=None, official=None):
    """A clearly separate structural simulation, never an issued recommendation."""
    from src.recommendations import review_tickets
    if not tickets or len({len(t) for t in tickets}) != 1:
        return None
    pick_n = len(tickets[0])
    union = sorted({n for t in tickets for n in t})
    regrouped = partition_cover(union, pick_n)
    if len(regrouped) >= len(tickets):
        return None
    result = review_tickets(regrouped, draw_numbers, structural=True, issue=issue, official=official)
    result.update(kind='post_draw_structural_replay' if draw_numbers is not None else 'unpublished_structural_preview',
                  actual_recommendation=False, saved_bets=len(tickets)-len(regrouped),
                  saved_cost=2.*(len(tickets)-len(regrouped)), same_number_union=True,
                  note='结构试算，未在当时发布，不计入实际推荐成绩。仅保留号码并集，单注命中和奖金可能改变。')
    return result
