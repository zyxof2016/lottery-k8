"""Eleven distinct pick-ten tickets, with an exact uniform top-prize certificate."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import comb
import re

from src.optimizer import _deterministic_permutation, generate_optimized_portfolio
from src.play_math import expand_compound
from src.play_plans import NumberMode, generate_compound
from src.probability import portfolio_top

NAME = 'jackpot_balanced_11'
LABEL = '选十头奖目标 · 11种均衡单式'
ASSUMPTION = '80号均匀无放回开20号；概率描述票组结构，不是模型预测准确度。'


@lru_cache(maxsize=1)
def layout():
    # Thirty distinct graph edges carry the numbers appearing in two tickets.
    # Removing a matching from the 6-regular circulant leaves degrees 5 or 6.
    edges = {tuple(sorted((i, (i + step) % 11))) for i in range(11) for step in (1, 2, 3)}
    edges -= {(0, 1), (3, 4), (6, 7)}
    tickets = [[] for _ in range(11)]
    for number, (a, b) in enumerate(sorted(edges), 1):
        tickets[a].append(number); tickets[b].append(number)
    number = 31
    for ticket in tickets:
        while len(ticket) < 10:
            ticket.append(number); number += 1
    assert number == 81
    return tuple(tuple(ticket) for ticket in tickets)


def generate(issue, seed=886688, *, per_issue=True):
    if not isinstance(issue, str) or not re.fullmatch(r'\d{7}', issue) or type(seed) is not int:
        raise ValueError('头奖票组须指定7位期号及整数种子')
    if type(per_issue) is not bool:
        raise ValueError('选号机制无效')
    tag = issue if per_issue else 'fixed'
    permutation = _deterministic_permutation(f'{NAME}:v1:{seed}:{tag}', 80)
    return [sorted(permutation[n-1] for n in ticket) for ticket in layout()]


def certificate(tickets):
    if (not isinstance(tickets, list) or len(tickets) != 11
            or any(len(t) != 10 or len(set(t)) != 10 or any(type(n) is not int or not 1 <= n <= 80 for n in t) for t in tickets)
            or len({tuple(sorted(t)) for t in tickets}) != 11):
        raise ValueError('头奖目标须为11种不同选十单式、成本22元')
    exposures = Counter(n for t in tickets for n in t)
    overlaps = Counter(len(set(a) & set(b)) for a, b in combinations(tickets, 2))
    if Counter(exposures.values()) != {1: 50, 2: 30} or overlaps != {0: 25, 1: 30}:
        raise ValueError('票组不符合均衡结构，不能沿用该精确证书')
    denominator = comb(80, 20)
    upper_numerator = 11 * comb(70, 10)
    gap_numerator = 30 * comb(61, 1) + 25
    numerator = upper_numerator - gap_numerator
    probability = numerator / denominator
    assert abs(portfolio_top(tickets)['value'] - probability) < 1e-19
    return {'version': 1, 'method': 'exact_inclusion_exclusion_no_three_top_events',
            'bets': 11, 'cost': 22, 'distinct_tickets': 11, 'union_size': 80,
            'exposure_counts': {'1': 50, '2': 30}, 'pair_overlap_counts': {'0': 25, '1': 30},
            'minimum_three_ticket_union': min(len(set(a)|set(b)|set(c)) for a,b,c in combinations(tickets,3)),
            'numerator': str(numerator), 'denominator': str(denominator),
            'upper_bound_numerator': str(upper_numerator), 'upper_bound_gap_numerator': str(gap_numerator),
            'top_probability': probability, 'top_odds': 1/probability,
            'uniform_union_upper_bound': upper_numerator/denominator,
            'relative_gap_to_upper_bound': gap_numerator/upper_numerator,
            'scope': 'any_11_pick10_tickets_under_uniform_20_of_80_draws',
            'global_optimum_claimed': False, 'assumption': ASSUMPTION,
            'proof': '每对合并19或20号；任意三注合并至少27号，不能同时全中。'
                     '精确并集为11*C(70,10)-30*C(61,1)-25，除以C(80,20)。'
                     '任何11注头奖概率不超过11倍单注概率；此证书给出距该上界的差。'}


def comparison(issue, seed=886688, *, per_issue=True):
    selected = generate(issue, seed, per_issue=per_issue)
    cert = certificate(selected)
    pool = generate_compound(10, issue, 11, seed,
        NumberMode.PER_ISSUE if per_issue else NumberMode.FIXED).compound_numbers
    _, recovery, _ = generate_optimized_portfolio(issue, seed, 'compound11_return', per_issue=per_issue)
    _, legacy, _ = generate_optimized_portfolio(issue, seed, 'disjoint_11', per_issue=per_issue)
    rows = []
    for key, label, tickets in (
        ('recovery', '原8＋1＋1＋1回本组票', recovery),
        ('compound', '原完整11码复式', expand_compound(10, pool)),
        ('legacy_spread', '已有11注分散单式', legacy),
        (NAME, LABEL, selected),
    ):
        top = portfolio_top(tickets)
        rows.append({'key': key, 'label': label, 'bets': len(tickets), 'cost': len(tickets)*2,
                     'distinct_tickets': len({tuple(sorted(t)) for t in tickets}),
                     'top_probability': top['value'], 'top_odds': 1/top['value'],
                     'probability_method': top['method']})
    return {'objective': 'at_least_one_pick10_ticket_hits_10', 'budget': 22,
            'rows': rows, 'certificate': cert,
            'relative_to_recovery': cert['top_probability']/rows[0]['top_probability'],
            'relative_to_compound': cert['top_probability']/rows[1]['top_probability'],
            'relative_to_legacy_spread': cert['top_probability']/rows[2]['top_probability'],
            'note': '同22元优先扩大不同的选十组合，重复倍投只增加命中后的份数。'
                    '均衡方案与已有分散11注的头奖概率几乎相同；主要差别来自相对回本组票减少重复。'
                    '并集覆盖80号不表示有一注全中；回本、见小奖与头奖是不同目标。' + ASSUMPTION}


def observation(tickets, draw=None):
    if draw is None:
        return {'max_hits': None, 'distance_to_top': None, 'top_bets': None,
                'distinct_top_tickets': None, 'has_top': None, 'at_least9': None, 'at_least8': None,
                'ticket_hits': None}
    hits = [len(set(ticket) & set(draw)) for ticket in tickets]
    distinct = {tuple(sorted(t)) for t,h in zip(tickets,hits) if h == 10}
    return {'max_hits': max(hits), 'distance_to_top': 10-max(hits),
            'top_bets': hits.count(10), 'distinct_top_tickets': len(distinct),
            'has_top': bool(distinct), 'at_least9': max(hits) >= 9, 'at_least8': max(hits) >= 8,
            'ticket_hits': hits}
