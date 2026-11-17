"""Exact prize distribution of a complete compound, without changing its pool."""
from math import comb, fsum

from src.play_math import BET_COST, compound_bet_count
from src.prizes import fixed_table, floating_plays, rules_metadata


def outcome(pick_n, pool_size, pool_hits, issue=None):
    if any(type(n) is not int for n in (pick_n, pool_size, pool_hits)):
        raise ValueError('玩法、号码数及命中数须为整数')
    bets = compound_bet_count(pick_n, pool_size)
    if not 0 <= pool_hits <= min(pool_size, 20):
        raise ValueError('复式池命中数无效')
    counts = {h: comb(pool_hits, h)*comb(pool_size-pool_hits, pick_n-h)
              for h in range(max(0, pick_n-pool_size+pool_hits), min(pick_n, pool_hits)+1)}
    table = fixed_table(issue)[pick_n]
    fixed = fsum(count*table.get(h, 0.) for h, count in counts.items())
    floating = counts.get(pick_n, 0) if pick_n in floating_plays(issue) else 0
    positive = any(h > 0 and count and (table.get(h, 0.) > 0 or h == pick_n)
                   for h, count in counts.items())
    any_prize = positive or counts.get(0, 0)*table.get(0, 0.) > 0
    cost = bets*BET_COST
    return {'pool_hits': pool_hits, 'ticket_hit_counts': {str(h): c for h, c in counts.items()},
            'fixed_prize': fixed, 'floating_top_tickets': floating,
            'total_prize': None if floating else fixed,
            'any_prize': bool(any_prize), 'positive_hit_prize': positive,
            'zero_hit_only': bool(any_prize and not positive),
            'fixed_break_even': fixed >= cost, 'fixed_profitable': fixed > cost,
            'top_prize': pool_hits >= pick_n}


def profile(pick_n, pool_size, issue=None):
    """Hypergeometric pool hits; count every expanded ticket with its multiplicity."""
    if type(pick_n) is not int or type(pool_size) is not int:
        raise ValueError('玩法及复式号码数须为整数')
    bets = compound_bet_count(pick_n, pool_size)
    denominator = comb(80, 20)
    rows = []
    for h in range(min(pool_size, 20)+1):
        outside = 20-h
        probability = (comb(pool_size, h)*comb(80-pool_size, outside)/denominator
                       if 0 <= outside <= 80-pool_size else 0.)
        rows.append({**outcome(pick_n, pool_size, h, issue), 'probability': probability})

    def rate(key):
        return fsum(row['probability'] for row in rows if row[key])

    def bounds(key):
        lower = rate(key)
        uncertain = fsum(row['probability'] for row in rows
                         if not row[key] and row['floating_top_tickets'])
        return [lower, min(1., lower+uncertain)]

    cost = bets*BET_COST
    expected = fsum(row['probability']*row['fixed_prize'] for row in rows)
    top, any_prize = rate('top_prize'), rate('any_prize')
    method = 'exact_complete_compound_hypergeometric'
    return {'pick_n': pick_n, 'pool_size': pool_size, 'bets': bets, 'cost': cost,
            'method': method, 'pool_hit_outcomes': rows,
            'top_prize': {'value': top, 'method': method, 'bounds': [top, top]},
            'any_prize': {'value': any_prize, 'method': method},
            'positive_hit_prize': rate('positive_hit_prize'),
            'zero_hit_only': rate('zero_hit_only'),
            'fixed_break_even': rate('fixed_break_even'),
            'fixed_profitable': rate('fixed_profitable'),
            'break_even_bounds': bounds('fixed_break_even'),
            'profitable_bounds': bounds('fixed_profitable'),
            'expected_fixed_prize': expected, 'expected_fixed_net': expected-cost,
            'rules': rules_metadata(issue),
            'assumption': '80号均匀无放回开20号；完整复式。换号与守号的单期理论概率相同，不代表预测优势。',
            'floating_note': '固定奖金不含浮动奖、额外派奖及限赔调整；浮动奖额未知时回本与盈利显示概率区间。'}


def summarize_outcomes(rows, issues, cost):
    if not rows or len(rows) != len(issues):
        raise ValueError('复式统计须有逐期结果及对应期号')
    def count(key):
        return sum(bool(r[key]) for r in rows)
    streak = longest = 0
    for row in rows:
        streak = 0 if row['any_prize'] else streak+1
        longest = max(longest, streak)
    fixed = fsum(r['fixed_prize'] for r in rows)
    return {'periods': len(rows), 'first_issue': issues[0], 'last_issue': issues[-1],
            'any_prize_periods': count('any_prize'), 'any_prize_rate': count('any_prize')/len(rows),
            'positive_hit_prize_periods': count('positive_hit_prize'),
            'zero_hit_only_periods': count('zero_hit_only'),
            'fixed_break_even_periods': count('fixed_break_even'),
            'floating_prize_periods': count('floating_top_tickets'),
            'longest_no_prize_streak': longest, 'total_cost': cost*len(rows),
            'total_fixed_prize': fixed, 'net_fixed': fixed-cost*len(rows)}
