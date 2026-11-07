"""Compact loss accounting for the actual frozen primary, independent of UI selection."""


def primary_review(primary, detail, explanation, draw_numbers=None):
    if primary is None:
        return None
    summary = detail['summary']
    rows = explanation['ranked_numbers']
    draw = None if draw_numbers is None else set(draw_numbers)
    covered = None if draw is None else sorted(n for n in draw if n in summary['unique_numbers'])
    missed = None if draw is None else [
        {'number': r['number'], 'fusion_rank': r['fusion_rank'], 'reason': r['gate_reason'],
         'stage': 'candidate_not_ticketed' if r['in_candidate_pool'] is True else
                  'outside_candidate_pool' if r['in_candidate_pool'] is False else 'unknown_evidence'}
        for r in rows if r['draw_hit'] and not r['selected']]
    stages = None if missed is None else {
        stage: sorted(r['number'] for r in missed if r['stage'] == stage)
        for stage in ('candidate_not_ticketed', 'outside_candidate_pool', 'unknown_evidence')}
    if draw is not None and len(covered) + sum(map(len, stages.values())) != 20:
        raise ValueError('主推荐复盘的覆盖与漏号必须完整分解20个开奖号')
    return {'strategy': primary['strategy'], 'status': 'pending' if draw is None else 'settled',
        'coverage_count': summary['coverage_count'], 'bets': summary['bets'], 'cost': summary['cost'],
        'covered_winner_count': None if covered is None else len(covered), 'covered_winners': covered,
        'missed_winner_count': None if missed is None else len(missed), 'missed_winners': missed,
        'loss_stages': stages, 'repeated_positions': summary['repeated_number_positions'],
        'observed_precision': None if covered is None else len(covered) / summary['coverage_count'],
        'observed_draw_coverage': None if covered is None else len(covered) / 20,
        'uniform_expected_hits': summary['coverage_count'] / 4,
        'ticket_hits': [t['hits'] for t in detail['tickets']], 'total_prize': summary['total_prize'],
        'net_profit': summary['net_profit'], 'ranking_reference_only': explanation['reference_only'],
        'note': '由原始冻结票组与已同步开奖核算，不重新选号。漏号解释算法的取舍，不解释随机号码为何开出；本期命中比例不是下期中奖概率。'}
