"""Outcome-free, versioned primary recommendation for future daily archives.

Only actual frozen model plans compete. Set containment guarantees retention
of distinct winning numbers, not ticket prizes or predictive superiority.
"""
VERSION = 1
MAX_BETS = 4
BASELINE = 'fusion_adaptive'


def primary_recommendation(forecast, efficiency):
    base = forecast['variants'][BASELINE]
    original = {n for ticket in base['tickets'] for n in ticket}
    plans = {BASELINE: base, **{name: plan for name, plan in efficiency.items()
             if plan.get('basis') in ('model', 'same_union')
             and plan.get('objective') == 'unique_number_coverage'}}
    rows = []
    for name, plan in plans.items():
        tickets = plan['tickets']
        pool = {n for ticket in tickets for n in ticket}
        valid = (bool(tickets) and all(len(t) == 10 and len(set(t)) == 10
                 and all(type(n) is int and 1 <= n <= 80 for n in t) for t in tickets))
        rows.append({'strategy': name, 'bets': len(tickets), 'cost': 2 * len(tickets),
            'coverage': len(pool), 'repeated_positions': sum(map(len, tickets)) - len(pool),
            'preserves_baseline_union': original <= pool,
            'within_budget': len(tickets) <= MAX_BETS,
            'eligible': valid and len(tickets) <= MAX_BETS and original <= pool})
    eligible = [r for r in rows if r['eligible']]
    winner = min(eligible, key=lambda r: (-r['coverage'], r['bets'], r['strategy'])) if eligible else next(r for r in rows if r['strategy'] == BASELINE)
    tickets = [list(t) for t in plans[winner['strategy']]['tickets']]
    pool = {n for ticket in tickets for n in ticket}
    return {'version': VERSION, 'algorithm': 'preserve_then_maximize_unique_v1',
        'issue': forecast['issue'], 'data_cutoff': forecast['data_cutoff'],
        'strategy': winner['strategy'], 'tickets': tickets, 'numbers': sorted(pool),
        'bets': len(tickets), 'cost': 2 * len(tickets), 'coverage': len(pool),
        'repeated_positions': sum(map(len, tickets)) - len(pool),
        'budget': {'maximum_bets': MAX_BETS, 'maximum_cost': 2 * MAX_BETS},
        'fallback': not bool(eligible), 'within_budget': winner['within_budget'],
        'baseline_strategy': BASELINE, 'baseline_numbers': sorted(original),
        'added_numbers': sorted(pool - original), 'dropped_numbers': sorted(original - pool),
        'preserves_baseline_union': original <= pool,
        'attains_capacity': len(pool) == min(80, sum(map(len, tickets))),
        'candidates': sorted(rows, key=lambda r: r['strategy']),
        'selection_rule': '开奖前固定规则：在已生成的选十模型方案中，最多4注并保留原融合全部号码，先最大化不同号码数，再最小化注数；同分按策略名排序。无可行方案则保留原融合并明确标记预算回退。',
        'rationale': ('预算内保留原融合号码并最大化不同号码覆盖；每个号码与票组均随本档案冻结。'
                      if eligible else '没有同时满足4注预算与保留原号码的选十方案，回退到原融合，未强行丢号。'),
        'prediction_advantage_established': False,
        'note': '仅优化覆盖结构；原融合号码不丢失时，不同开奖号覆盖不会减少。新增号可能未开出，逐注奖金和收益可能下降。'}


def checked_primary(payload):
    """Read only the issued policy; legacy archives never acquire a new one."""
    primary = payload.get('primary_recommendation') if payload.get('kind') == 'daily' else None
    if primary is None:
        return None
    name = primary['strategy']
    plan = payload.get('efficiency', {}).get(name) or payload['forecast']['variants'].get(name)
    if (plan is None or primary['tickets'] != plan['tickets']
            or primary['issue'] != payload['issue'] or primary['data_cutoff'] != payload['data_cutoff']
            or primary['numbers'] != sorted({n for t in plan['tickets'] for n in t})
            or primary['bets'] != len(plan['tickets']) or primary['cost'] != 2 * len(plan['tickets'])
            or primary['coverage'] != len(primary['numbers'])):
        raise ValueError('冻结主推荐与实际票组不一致')
    return primary
