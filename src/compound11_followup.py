"""Same-pool cash recovery from actual daily tickets; never synthesize history."""
from src.compound11 import omission_weights, ticket_groups

BASELINE = 'preset:pick10_compound_11'
RETURN = 'preset:compound11_return'
STRATEGIES = (BASELINE, RETURN)


def _actual(detail, expected_weights):
    if detail is None:
        return None
    tickets = [row['numbers'] for row in detail['tickets']]
    pool, weights = omission_weights(tickets)
    if sorted(w for w in weights if w) != sorted(expected_weights):
        raise ValueError('实际11号票组的倍数与预设名称不一致')
    summary = detail['summary']
    if summary['cost'] != 22 or summary['unique_numbers'] != pool:
        raise ValueError('实际11号对照的号码池或成本不一致')
    return {'pool_numbers': pool, 'cost': summary['cost'], 'bets': summary['bets'],
            'covered_winners': summary['covered_winners'], 'hits': summary['covered_winner_count'],
            'draw_recall': summary['draw_recall'], 'hit_histogram': summary['hit_histogram'],
            'fixed_prize': summary['fixed_prize'], 'total_prize': summary['total_prize'],
            'prize_complete': summary['prize_complete'], 'net_profit': summary['net_profit'],
            'break_even': summary['break_even'], 'profitable': summary['profitable'],
            'ticket_groups': ticket_groups(tickets)}


def issued_row(row, details):
    baseline = _actual(details.get(BASELINE), [1]*11)
    candidate = _actual(details.get(RETURN), [8, 1, 1, 1])
    same = None if baseline is None or candidate is None else (
        baseline['pool_numbers'] == candidate['pool_numbers'] and baseline['cost'] == candidate['cost'])
    return {'issue': row['issue'], 'status': row['status'],
            'eligible_for_aggregate': row['eligible_for_aggregate'],
            'exclusion_reasons': row['exclusion_reasons'], 'source_sha256': row['archive_sha256'],
            'raw_file': row['raw_file'], 'baseline': baseline, 'return_allocation': candidate,
            'same_pool_same_budget': same,
            'pair_eligible': bool(row['eligible_for_aggregate'] and same),
            'pair_note': '只比较实际共同发布的同池22元方案' if same else
                         '当期日档案未同时包含两种组票，不补造缺失方案' if same is None else
                         '号码池或成本不同，不纳入同池回本对照'}


def _summary(rows, key):
    observed = [row[key] for row in rows if row['eligible_for_aggregate'] and row[key] is not None]
    complete = [value for value in observed if value['prize_complete']]
    n, known = len(observed), len(complete)
    return {'periods': n, 'prize_complete_periods': known,
            'mean_hits': sum(v['hits'] for v in observed)/n if n else None,
            'total_cost': sum(v['cost'] for v in observed),
            'total_prize': sum(v['total_prize'] for v in complete) if n and known == n else None,
            'net_profit': sum(v['net_profit'] for v in complete) if n and known == n else None,
            'break_even_periods': sum(v['break_even'] for v in complete),
            'profitable_periods': sum(v['profitable'] for v in complete),
            'break_even_rate': sum(v['break_even'] for v in complete)/known if known else None,
            'pending_periods': sum(r['status'] == 'pending' and r[key] is not None for r in rows),
            'missing_daily_plan_periods': sum(r[key] is None for r in rows)}


def followup(rows):
    pairs = [r for r in rows if r['pair_eligible']]
    complete = [r for r in pairs if r['baseline']['prize_complete'] and r['return_allocation']['prize_complete']]
    return {'schema_version': 1, 'scope': 'actual_daily_publications_only', 'rows': rows,
            'baseline_strategy': BASELINE, 'return_strategy': RETURN,
            'baseline': _summary(rows, 'baseline'), 'return_allocation': _summary(rows, 'return_allocation'),
            'paired': {'periods': len(pairs), 'issues': [r['issue'] for r in pairs],
                'baseline': _summary(pairs, 'baseline'),
                'return_allocation': _summary(pairs, 'return_allocation'),
                'prize_complete_periods': len(complete),
                'mean_hit_delta': sum(r['return_allocation']['hits']-r['baseline']['hits'] for r in pairs)/len(pairs) if pairs else None,
                'baseline_break_even_periods': sum(r['baseline']['break_even'] for r in complete),
                'return_break_even_periods': sum(r['return_allocation']['break_even'] for r in complete),
                'total_net_delta': sum(r['return_allocation']['net_profit']-r['baseline']['net_profit'] for r in complete) if complete else None},
            'note': '这里只统计实际日档案。待开奖、缺少组票和未通过签署校验的期数不按零命中或亏损计入；'
                    '回本比例以奖额完整的已开奖期为分母。手动留档可在本期档案中另查。'
                    '相同11号池的覆盖数相同，倍投只改变奖额分布；零命中退回22元属于回本，不属于盈利。'
                    '既有日档案不追加方案，新预设从下一份尚未冻结的日档案开始纳入。'}
