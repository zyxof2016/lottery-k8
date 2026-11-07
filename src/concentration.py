"""Bounded exact portfolio enumeration and factual dispersion diagnostics.

Allocation cells contain numbers with identical ticket memberships. Enumerating
cell hit counts, weighted by binomial coefficients, avoids enumerating 80-choose-20
draws or keeping large simulation matrices. No outcome is used to construct bets.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import comb, prod, fsum

from src.prizes import current_rules, fixed_table, floating_plays, rules_metadata


def pair_wheel(numbers):
    """Three distinct pick-four bets on six numbers; each number appears twice."""
    numbers = list(numbers)
    if len(numbers) != 6 or len(set(numbers)) != 6 or any(type(n) is not int or not 1 <= n <= 80 for n in numbers):
        raise ValueError('轮转须使用6个不同的1～80号码')
    a, b, c = numbers[:2], numbers[2:4], numbers[4:]
    return [sorted(a+b), sorted(b+c), sorted(a+c)]


@lru_cache(maxsize=128)
def _exact(cells, picks, legacy):
    union = sum(size for _, size in cells)
    table = fixed_table('2025349' if legacy else None)
    floats = floating_plays('2025349' if legacy else None)
    # Each row stores integer subset counts; no Monte Carlo error or fitting.
    rows = {h: {'subsets': 0, 'any': 0, 'break_even': 0, 'prize_sum': 0.,
                'minimum_fixed_prize': float('inf'), 'maximum_fixed_prize': 0.}
            for h in range(min(union, 20)+1)}
    max_hits = [0.]*(max(picks)+1)
    denominator = comb(80, 20)
    terms = []
    for allocation in product(*(range(size+1) for _, size in cells)):
        h = sum(allocation)
        if h > 20 or 20-h > 80-union:
            continue
        ways = prod(comb(size, k) for (_, size), k in zip(cells, allocation))
        hits = [sum(k for (mask, _), k in zip(cells, allocation) if mask & (1 << j))
                for j in range(len(picks))]
        prize = fsum(table[n].get(k, 0.) for n, k in zip(picks, hits))
        won = any(table[n].get(k, 0.) > 0 or (n in floats and k == n) for n, k in zip(picks, hits))
        row = rows[h]
        row['subsets'] += ways
        row['any'] += ways*won
        row['break_even'] += ways*(prize >= 2*len(picks))
        row['prize_sum'] += ways*prize
        row['minimum_fixed_prize'] = min(row['minimum_fixed_prize'], prize)
        row['maximum_fixed_prize'] = max(row['maximum_fixed_prize'], prize)
        weight = ways*comb(80-union, 20-h)/denominator
        max_hits[max(hits)] += weight
    conditional = []
    for h, row in rows.items():
        if not row['subsets']:
            continue
        assert row['subsets'] == comb(union, h)
        probability = comb(union, h)*comb(80-union, 20-h)/denominator
        any_p, break_p = row['any']/row['subsets'], row['break_even']/row['subsets']
        expected = row['prize_sum']/row['subsets']
        conditional.append({'covered_winners': h, 'subset_count': row['subsets'],
            'pool_probability': probability, 'any_prize': any_p, 'fixed_break_even': break_p,
            'expected_fixed_prize': expected, 'minimum_fixed_prize': row['minimum_fixed_prize'],
            'maximum_fixed_prize': row['maximum_fixed_prize']})
        terms.append((probability*any_p, probability*break_p, probability*expected))
    return {'available': True, 'method': 'exact_membership_cell_enumeration',
        'coverage': union, 'bets': len(picks), 'cost': 2.*len(picks),
        'any_prize': fsum(t[0] for t in terms), 'fixed_break_even': fsum(t[1] for t in terms),
        'expected_fixed_prize': fsum(t[2] for t in terms),
        'expected_fixed_net': fsum(t[2] for t in terms)-2*len(picks),
        'max_ticket_hits_pmf': max_hits, 'conditional': conditional,
        'allocation_states': prod(size+1 for _, size in cells)}


def exact_portfolio(tickets, *, issue=None):
    """Exact uniform probabilities for bounded portfolios, including mixed plays.

    The limit is a computation bound, never an approximate probability. Fixed
    break-even excludes floating awards, promotions and payout adjustments.
    """
    if not tickets or any(not 1 <= len(t) <= 10 or len(set(t)) != len(t)
                          or any(type(n) is not int or not 1 <= n <= 80 for n in t) for t in tickets):
        raise ValueError('无效票组')
    memberships = {}
    for j, ticket in enumerate(tickets):
        for n in ticket:
            memberships[n] = memberships.get(n, 0) | (1 << j)
    cells = tuple(sorted(Counter(memberships.values()).items()))
    if len(tickets) > 12 or len(memberships) > 24 or prod(size+1 for _, size in cells) > 100000:
        return {'available': False, 'reason': 'portfolio_exceeds_exact_computation_bound'}
    result = _exact(cells, tuple(map(len, tickets)), not current_rules(issue))
    return {**result, 'rules': rules_metadata(issue),
        'assumption': '均匀20/80开奖；命中池内的具体子集等可能，不代表模型预测能力。',
        'prize_basis': '基础固定奖，不含浮动奖、额外派奖、限赔调整；回本按整组成本计算。'}


def dispersion_review(ticket_rows, draw_numbers):
    """Describe issued bets only; never rearrange known winners into new bets."""
    union = {n for t in ticket_rows for n in t['numbers']}
    pair_count = len(ticket_rows)*(len(ticket_rows)-1)//2
    exposures = Counter(n for t in ticket_rows for n in t['numbers'])
    # Sum C(exposure, 2) is the total intersection over every pair of bets.
    overlap_sum = sum(c*(c-1)//2 for c in exposures.values())
    result = {'basis': 'computed_from_archived_tickets', 'forecast_changed': False,
              'mean_pair_overlap': overlap_sum/pair_count if pair_count else 0.,
              'covered_winners_without_prize': None, 'winning_number_positions': None,
              'winning_positions_in_losing_bets': None, 'best_ticket_share_of_covered': None,
              'hit_histogram_by_play': None, 'status': 'pending'}
    if draw_numbers is None:
        return result
    draw = set(draw_numbers)
    covered = union & draw
    prize_covered = {n for t in ticket_rows if t['result'] != 'no_prize' for n in t['hit_numbers']}
    histograms = {}
    for t in ticket_rows:
        hist = histograms.setdefault(str(t['pick_n']), {})
        hist[str(t['hits'])] = hist.get(str(t['hits']), 0)+1
    any_prize = any(t['result'] != 'no_prize' for t in ticket_rows)
    result.update(covered_winners_without_prize=sorted(covered-prize_covered),
        winning_number_positions=sum(t['hits'] for t in ticket_rows),
        winning_positions_in_losing_bets=sum(t['hits'] for t in ticket_rows if t['result']=='no_prize'),
        best_ticket_share_of_covered=max(t['hits'] for t in ticket_rows)/len(covered) if covered else None,
        hit_histogram_by_play=histograms,
        status='has_prize' if any_prize else 'covered_without_prize' if covered else 'no_winner_covered')
    return result
