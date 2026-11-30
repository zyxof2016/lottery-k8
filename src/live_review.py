"""Read-only monitoring of actual daily publications, never historical reforecasts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import re

from src.fetcher import load_from_csv
from src.jackpot_review import prize_split
from src.prizes import load_official_prizes
from src.recommendations import daily_plans, review_tickets
from src.research.audit import aware_time, digest, history_digest, read_checked
from src.research.timestamp import verify_timestamp


PAIRS = (
    ('model2_minus_uniform2', 'efficiency:model:2', 'efficiency:uniform:2', True),
    ('model25_minus_uniform25', 'efficiency:pool:model:25', 'efficiency:pool:uniform:25', True),
    ('model4_minus_uniform4', 'efficiency:model:4', 'efficiency:uniform:4', True),
    ('model3_minus_uniform3', 'efficiency:model:3', 'efficiency:uniform:3', True),
    ('model35_minus_uniform35', 'efficiency:pool:model:35', 'efficiency:pool:uniform:35', True),
    ('model5_minus_uniform5', 'efficiency:model:5', 'efficiency:uniform:5', True),
    ('model60_minus_uniform60', 'efficiency:pool:model:60', 'efficiency:pool:uniform:60', True),
    ('model70_minus_uniform70', 'efficiency:pool:model:70', 'efficiency:pool:uniform:70', True),
    ('compact_minus_original', 'efficiency:compact', 'fusion_adaptive', False),
    ('model4_minus_original', 'efficiency:model:4', 'fusion_adaptive', False),
)


def _structure(tickets):
    # A relabelling of numbers preserves every ticket overlap, including higher orders.
    union = {n for ticket in tickets for n in ticket}
    return (len(tickets), sorted(Counter(tuple(i for i, t in enumerate(tickets) if n in t)
                                         for n in union).items()))


def loss_attribution(plan, draw_numbers):
    """Disjoint, exhaustive outcome buckets for an original frozen model pipeline."""
    draw = None if draw_numbers is None else set(draw_numbers)
    top = set(plan['fusion_top_k']); pool = set(plan['candidate_pool'])
    union = {n for ticket in plan['tickets'] for n in ticket}
    if not union <= pool:
        raise ValueError('冻结票组包含候选池外号码')
    buckets = {
        'covered': union,
        'candidate_not_ticketed': pool - union,
        'removed_by_rescue': top - pool,
        'below_fusion_cutoff': set(range(1, 81)) - (top | pool),
    }
    return {key: None if draw is None else sorted(numbers & draw)
            for key, numbers in buckets.items()}


def _metrics(summary):
    keys = ('bets', 'cost', 'coverage_count', 'repeated_number_positions',
            'covered_winner_count', 'max_ticket_hits', 'prize_tickets',
            'total_prize', 'net_profit', 'prize_complete')
    return {key: summary[key] for key in keys} | {
        'uniform_expected_hits': summary['coverage_count'] / 4,
        'coverage_lift': None if summary['covered_winner_count'] is None else
                         summary['covered_winner_count'] - summary['coverage_count'] / 4,
    }


def _prize_parts(complete):
    """Split only when every complete row already separates the two prize sources."""
    if not complete or any(row.get('zero_hit_prize') is None or row.get('awarded_positive_prize') is None
                           for row in complete):
        return None, None, None
    zero = sum(row['zero_hit_prize'] for row in complete)
    positive = sum(row['awarded_positive_prize'] for row in complete)
    if zero + positive != sum(row['total_prize'] for row in complete):
        raise ValueError('累计奖金不能按零命中返奖与命中号码获奖拆开')
    return zero, positive, sum(row.get('only_zero_hit_prize') is True for row in complete)


def _aggregate(rows):
    count = len(rows)
    complete = [row for row in rows if row['prize_complete']]
    cost = sum(row['cost'] for row in rows)
    winnings = sum(row['total_prize'] for row in complete)
    complete_cost = sum(row['cost'] for row in complete)
    zero, positive, only_zero_periods = _prize_parts(complete)
    return {
        'periods': count,
        'mean_coverage': sum(row['coverage_count'] for row in rows) / count,
        'mean_hits': sum(row['covered_winner_count'] for row in rows) / count,
        'mean_uniform_expected_hits': sum(row['uniform_expected_hits'] for row in rows) / count,
        'mean_lift': sum(row['coverage_lift'] for row in rows) / count,
        'mean_repeated_positions': sum(row['repeated_number_positions'] for row in rows) / count,
        'total_cost': cost,
        'prize_complete_periods': len(complete),
        'complete_cost': complete_cost,
        'complete_prize': winnings,
        'complete_zero_hit_prize': zero,
        'complete_awarded_positive_prize': positive,
        'complete_net': winnings - complete_cost,
        'total_prize': winnings if len(complete) == count else None,
        'total_zero_hit_prize': zero if len(complete) == count else None,
        'total_awarded_positive_prize': positive if len(complete) == count else None,
        'only_zero_hit_periods': only_zero_periods if len(complete) == count else None,
        'net_profit': winnings - cost if len(complete) == count else None,
        'roi': (winnings - cost) / cost if len(complete) == count else None,
    }


def daily_ledger(data, limit=30):
    from src.budget_review import TIERS, aggregate_budget_steps, issued_budget_curve
    from src.compound11_followup import STRATEGIES as COMPOUND11, issued_row, followup
    from src.frozen_number_rank import SIZES, comparison_view
    if type(limit) is not int or not 1 <= limit <= 120:
        raise ValueError('复盘窗口须为1～120期')
    records = load_from_csv(data / 'kl8_history.csv')
    draws = {r.issue: r for r in records}
    paths = {p.stem: p for p in (data / 'recommendations/daily').glob('*.json')
             if re.fullmatch(r'\d{7}', p.stem)}
    issues = sorted(set(draws) | set(paths), reverse=True)[:limit]
    rows = []; aggregates = defaultdict(list); paired = defaultdict(list); compound11_rows = []
    prefix_hashes = {}; tickets_by_issue = {}; trusted = set()
    number_comparisons = []
    for issue in issues:
        draw = draws.get(issue)
        row = {'issue': issue, 'draw_date': draw.draw_date.isoformat() if draw else None,
               'status': 'settled' if draw else 'pending', 'strategies': {},
               'eligible_for_aggregate': False, 'exclusion_reasons': []}
        rows.append(row)
        if issue not in paths:
            row.update(status='missing', exclusion_reasons=['missing_daily_archive'])
            continue
        path = paths[issue]; envelope = read_checked(path); payload = envelope['payload']
        if payload['kind'] != 'daily' or payload['issue'] != issue:
            raise ValueError('每日档案期号或类型不匹配')
        cutoff_issue = payload['data_cutoff']
        if cutoff_issue not in prefix_hashes:
            prefix_hashes[cutoff_issue] = history_digest([r for r in records if r.issue <= cutoff_issue])
        if prefix_hashes[cutoff_issue] != payload['input_history_sha256']:
            raise ValueError('推荐输入历史前缀已变化')
        stamp = verify_timestamp(path)
        cutoff = aware_time(payload['operational_cutoff']) if payload.get('operational_cutoff') else None
        timely = bool(stamp and cutoff and aware_time(stamp['signed_at']) < cutoff
                      and aware_time(payload['published_at']) <= aware_time(stamp['signed_at']))
        reasons = row['exclusion_reasons']
        if not timely: reasons.append('independent_timely_timestamp_unavailable')
        if cutoff_issue >= issue or payload.get('known_outcome_at_generation'):
            reasons.append('known_outcome_or_noncausal_cutoff')
        if draw and payload.get('expected_draw_date') != draw.draw_date.isoformat():
            reasons.append('inferred_date_mismatch')
        eligible = draw is not None and not reasons
        if not draw: reasons.append('pending_draw')
        plans = daily_plans(payload)
        row.update(eligible_for_aggregate=eligible, archive_sha256=envelope['sha256'],
                   input_history_sha256=payload['input_history_sha256'],
                   data_cutoff=cutoff_issue, published_at=payload['published_at'], timestamp=stamp,
                   timestamp_before_operational_cutoff=timely,
                   schedule_verified=payload.get('schedule_verified', False),
                   actual_strategy_count=len(plans),
                   efficiency_version=payload.get('settings', {}).get('efficiency_version', 0),
                   raw_file=f'/api/recommendations/files/daily/{issue}.json')
        comparison = comparison_view(payload, draw.numbers if draw else None)
        if comparison is not None:
            number_comparisons.append({'issue': issue, 'eligible': eligible, 'fitted': comparison['fitted'],
                'status': comparison['status'], 'pools': comparison['pools'], 'raw_file': row['raw_file']})
        official = load_official_prizes(data, issue, draw)
        tickets_by_issue[issue] = {n: p['tickets'] for n, p in plans.items()}
        tier_details={}; compound11_details={}
        for name, plan in plans.items():
            detail = review_tickets(plan['tickets'], draw.numbers if draw else None,
                                    issue=issue, official=official)
            summary = detail['summary']
            split = prize_split(detail['tickets'])
            if summary['prize_complete'] and (split['known'] is not True
                    or split['zero_hit_prize'] + split['awarded_positive_prize'] != summary['total_prize']):
                raise ValueError('完整奖额缺少零命中返奖与命中号码获奖拆分')
            if name in TIERS.values():tier_details[name]=detail
            if name in COMPOUND11:compound11_details[name]=detail
            row['strategies'][name] = _metrics(summary) | {
                'zero_hit_prize': split['zero_hit_prize'],
                'awarded_positive_prize': split['awarded_positive_prize'],
                'only_zero_hit_prize': split['only_zero_hit_prize']}
            if eligible: aggregates[name].append((issue, row['strategies'][name]))
        compound11_rows.append(issued_row(row, compound11_details))
        row['budget_curve']=issued_budget_curve(tier_details,draw.numbers if draw else None)
        baseline = payload['forecast']['variants'].get('fusion_adaptive')
        row['original_fusion_loss'] = loss_attribution(baseline, draw.numbers if draw else None) if baseline else None
        if eligible: trusted.add(issue)
    for issue in sorted(trusted):
        row = next(r for r in rows if r['issue'] == issue)
        for name, left, right, matched in PAIRS:
            if left not in row['strategies'] or right not in row['strategies']: continue
            a = row['strategies'][left]; b = row['strategies'][right]
            same = _structure(tickets_by_issue[issue][left]) == _structure(tickets_by_issue[issue][right])
            if matched and not same: continue
            original = {n for t in tickets_by_issue[issue][right] for n in t}
            proposed = {n for t in tickets_by_issue[issue][left] for n in t}
            paired[name].append({'issue': issue, 'hit_delta': a['covered_winner_count'] - b['covered_winner_count'],
                'cost_delta': a['cost'] - b['cost'],
                'net_delta': None if a['net_profit'] is None or b['net_profit'] is None else a['net_profit'] - b['net_profit'],
                'same_structure': same, 'preserves_original_union': original <= proposed})
    comparisons = []
    for name, left, right, matched in PAIRS:
        pairs = paired[name]; net = [p['net_delta'] for p in pairs if p['net_delta'] is not None]
        comparisons.append({'name': name, 'left': left, 'right': right, 'same_budget_structure_required': matched,
            'periods': len(pairs), 'issues': [p['issue'] for p in pairs],
            'mean_hit_delta': sum(p['hit_delta'] for p in pairs) / len(pairs) if pairs else None,
            'total_cost_delta': sum(p['cost_delta'] for p in pairs) if pairs else None,
            'complete_net_delta': sum(net) if net else None, 'prize_complete_pairs': len(net),
            'preserves_original_union_all': all(p['preserves_original_union'] for p in pairs) if pairs else None,
            'rows': pairs})
    number_monitor = {}
    if number_comparisons:
        included = [r for r in number_comparisons if r['eligible']]
        count = len(included)
        number_monitor['frozen_number_monitor'] = {
            'rows': number_comparisons, 'eligible_periods': count,
            'fitted_periods': sum(r['fitted'] for r in included),
            'sizes': [{'size': size, **{
                metric: sum(r['pools'][i][metric] for r in included) / count if count else None
                for metric in ('original_hits', 'candidate_hits', 'hit_delta')}} for i, size in enumerate(SIZES)],
        }
    return {'available': bool(paths), 'schema_version': 1,
        'generated_at': datetime.now(timezone.utc).isoformat(), 'limit': limit,
        'scope': 'actual_daily_archives_readonly_not_preregistered_confirmation',
        'rows': rows, 'window_first_issue': min(issues) if issues else None,
        'window_last_issue': max(issues) if issues else None,
        'eligible_periods': len(trusted), 'pending_periods': sum(r['status'] == 'pending' for r in rows),
        'missing_periods': sum(r['status'] == 'missing' for r in rows),
        'excluded_settled_periods': sum(r['status'] == 'settled' and not r['eligible_for_aggregate'] for r in rows),
        'strategies': [{'name': name, 'issues': [i for i, _ in values],
                        **_aggregate([v for _, v in values])} for name, values in sorted(aggregates.items())],
        'comparisons': comparisons, 'budget_steps':aggregate_budget_steps(rows),
        'compound11_monitor': followup(compound11_rows),
        **number_monitor,
        'inference': None, 'default_replacement_allowed': False,
        'note': '仅汇总有及时独立签署、历史前缀一致且未获知本期开奖结果的每日实际冻结档案；'
                '待开奖、缺档和未验证档案不计入均值。各策略只用其真实存在的期数，配对只用共同期。'
                '均匀期望为当期不同号码数÷4，不是额外模拟样本。当前窗口可反复查看，仅作描述性监测，'
                '不出显著性结论，不按单期奖金或短期排名自动换默认模型；正式确认日程另行冻结。'
                '基础奖金拆成命中号码获奖和零命中返奖；对不上原合计时拒绝这张表，不把未知金额当成0。'}


def ledger_digest(report):
    """Stable content identifier, excluding only the read time."""
    return digest({k: v for k, v in report.items() if k != 'generated_at'})
