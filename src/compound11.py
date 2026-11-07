"""Exact 11-number pick-ten portfolios; optimize cash recovery, not prediction.

An omitted-number weight records how many copies of that ten-number ticket
are bought. All 55 integer partitions of eleven with at least two nonzero
weights represent every allocation up to relabelling, while retaining 11 numbers.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from math import comb

from src.prizes import current_rules, fixed_table, rules_metadata

COST = 22
DENOMINATOR = comb(80, 20)


def omission_weights(tickets):
    if (len(tickets) != 11 or any(len(t) != 10 or len(set(t)) != 10 or
            any(type(n) is not int or not 1 <= n <= 80 for n in t) for t in tickets)):
        raise ValueError('11号回本组票须为11注有效选十、成本22元')
    pool = sorted({n for ticket in tickets for n in ticket})
    if len(pool) != 11:
        raise ValueError('11号回本组票须保留恰好11个不同号码')
    counts = Counter(next(iter(set(pool) - set(ticket))) for ticket in tickets)
    return pool, tuple(counts[n] for n in pool)


@lru_cache(maxsize=256)
def _profile(weights, modern):
    table = fixed_table(None if modern else '2025349')[10]
    table = {h: int(value) for h, value in table.items()}
    totals = Counter()
    rows = []
    for h in range(12):
        # Every particular h-subset of the pool has this many possible draws.
        ways = comb(69, 20-h)
        cases = Counter()
        prizes = []
        for mask in range(1 << 11):
            if mask.bit_count() != h:
                continue
            omitted_hits = sum(w for i, w in enumerate(weights) if mask & (1 << i))
            fixed = (11-omitted_hits)*table.get(h, 0) + omitted_hits*table.get(h-1, 0)
            floating = 11-omitted_hits if h == 10 else omitted_hits if h == 11 else 0
            prizes.append(fixed)
            cases['fixed_break_even'] += fixed >= COST
            cases['fixed_profitable'] += fixed > COST
            cases['floating_return_uncertain'] += fixed < COST and floating > 0
            cases['refund_only'] += fixed == COST and floating == 0
            cases['any_prize'] += fixed > 0 or floating > 0
            cases['top_prize'] += floating > 0
            cases['fixed_prize'] += fixed
        for name, count in cases.items():
            totals[name] += count*ways
        rows.append({'pool_hits': h, 'probability': comb(11, h)*ways/DENOMINATOR,
            'fixed_prize_min': min(prizes), 'fixed_prize_max': max(prizes),
            'conditional_fixed_break_even': cases['fixed_break_even']/comb(11, h),
            'conditional_floating_return_uncertain': cases['floating_return_uncertain']/comb(11, h)})
    lower = totals['fixed_break_even']/DENOMINATOR
    uncertain = totals['floating_return_uncertain']/DENOMINATOR
    return {'fixed_break_even': lower, 'break_even_bounds': [lower, lower+uncertain],
        'fixed_profitable': totals['fixed_profitable']/DENOMINATOR,
        'refund_only': totals['refund_only']/DENOMINATOR,
        'any_prize': totals['any_prize']/DENOMINATOR, 'top_prize': totals['top_prize']/DENOMINATOR,
        'expected_fixed_prize': totals['fixed_prize']/DENOMINATOR,
        'expected_fixed_net': totals['fixed_prize']/DENOMINATOR-COST,
        'floating_return_uncertain': uncertain, 'pool_hit_outcomes': rows,
        'distinct_tickets': sum(w > 0 for w in weights), 'maximum_multiplicity': max(weights),
        'break_even_numerator': totals['fixed_break_even']}


def profile(tickets, issue=None):
    _, weights = omission_weights(tickets)
    result = deepcopy(_profile(tuple(sorted(weights)), current_rules(issue)))
    result.pop('break_even_numerator')
    return {**result, 'cost': COST, 'bets': 11, 'pool_size': 11,
        'method': 'exact_uniform_20_of_80_pool_subset_enumeration', 'subset_count': 2048,
        'rules': rules_metadata(issue),
        'assumption': '80号均匀无放回开20号，按当期基础固定奖表；不含额外派奖和限赔调整。',
        'floating_note': '浮动奖额未知，未用虚构头奖金额凑回本；固定奖已足22元的事件计入下界。'}


def _partitions(n, minimum=1):
    if n == 0:
        yield ()
    for value in range(minimum, n+1):
        for rest in _partitions(n-value, value):
            yield (value, *rest)


@lru_cache(maxsize=2)
def allocation_certificate(modern=True):
    candidates = []
    for partition in _partitions(11):
        if len(partition) < 2:
            continue  # Eleven copies of one ticket would retain only ten numbers.
        weights = partition + (0,)*(11-len(partition))
        p = _profile(tuple(sorted(weights)), modern)
        # Among maximal recovery allocations, retain the most distinct tickets,
        # then minimize the largest multiple. This fixes 8+1+1+1 without a seed search.
        candidates.append((p['break_even_numerator'], len(partition), -max(partition), partition))
    best = max(candidates)
    return {'partitions_checked': len(candidates), 'weights': sorted(best[3], reverse=True),
        'fixed_break_even': best[0]/DENOMINATOR,
        'scope': '11_number_pool_11_pick10_bets_integer_multiplicities_uniform_draws',
        'tie_rule': 'most_distinct_tickets_then_smallest_maximum_multiple',
        'not_a_prediction_model': True}


def return_tickets(ordered_pool):
    if (len(ordered_pool) != 11 or len(set(ordered_pool)) != 11 or
            any(type(n) is not int or not 1 <= n <= 80 for n in ordered_pool)):
        raise ValueError('须提供11个不同的1～80号码')
    # Label order is frozen before observing any draw, never chosen from results.
    return [sorted(n for n in ordered_pool if n != omitted)
            for omitted, copies in zip(ordered_pool, (8, 1, 1, 1)) for _ in range(copies)]


def ticket_groups(tickets):
    return [{'numbers': list(ticket), 'multiple': count, 'cost': count*2}
            for ticket, count in Counter(tuple(sorted(t)) for t in tickets).items()]


def probabilities(tickets, issue=None):
    p = profile(tickets, issue)
    exact = lambda value: {'value': value, 'method': p['method'], 'bounds': [value, value]}
    return {'top_prize': exact(p['top_prize']), 'any_prize': exact(p['any_prize']),
        'fixed_break_even': exact(p['fixed_break_even']), 'break_even_bounds': p['break_even_bounds'],
        'fixed_profitable': exact(p['fixed_profitable']), 'expected_fixed_prize': p['expected_fixed_prize'],
        'rules': p['rules'], 'assumption': p['assumption']}
