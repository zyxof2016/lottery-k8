"""Descriptive jackpot loss and cash accounting; never generates or selects tickets."""
from functools import lru_cache
from math import comb, exp, fsum, log1p, sqrt

import numpy as np

from src.research.audit import digest

SAMPLES = 65536
SEED = 20261104
ASSUMPTION = '均匀、独立地从80号中抽20号；仅比较原票组结构，不代表预测能力。'


def _signature(tickets):
    if (len(tickets) != 11 or any(len(t) != 10 or len(set(t)) != 10
            or any(type(n) is not int or not 1 <= n <= 80 for n in t) for t in tickets)):
        raise ValueError('头奖诊断须使用原11注选十票组')
    # Relabel numbers by their ticket membership. This preserves every overlap,
    # including duplicate tickets, and lets identical structures share a cache.
    return tuple(sorted(sum(1 << i for i, t in enumerate(tickets) if n in t) for n in range(1, 81)))


@lru_cache(maxsize=128)
def _distribution(signature):
    tickets = np.array([[n for n, mask in enumerate(signature) if mask & (1 << i)]
                        for i in range(11)])
    active = sum(mask != 0 for mask in signature)
    distinct = len({tuple(t) for t in tickets})
    if active == 11 and distinct == 11:
        pmf = [0.] * 11
        for h in range(12):
            pmf[min(h, 10)] += comb(11, h) * comb(69, 20-h) / comb(80, 20)
        return tuple(pmf), 'exact_hypergeometric_full_11_pool'
    rng = np.random.default_rng(SEED)
    counts = np.zeros(11, dtype=np.int64)
    for start in range(0, SAMPLES, 1024):
        size = min(1024, SAMPLES-start)
        indices = np.argpartition(rng.random((size, 80)), 20, axis=1)[:, :20]
        drawn = np.zeros((size, 80), dtype=bool)
        drawn[np.arange(size)[:, None], indices] = True
        maximum = drawn[:, tickets].sum(axis=2).max(axis=1)
        counts += np.bincount(maximum, minlength=11)
    return tuple(float(n)/SAMPLES for n in counts), 'uniform_monte_carlo_preserving_all_ticket_overlap'


def max_hits_reference(tickets, observed=None):
    pmf, method = _distribution(_signature(tickets))
    def quantile(p):
        return next(i for i in range(11) if fsum(pmf[:i+1]) >= p)
    cdf = None if observed is None or observed >= 8 else fsum(pmf[:observed+1])
    exact = method.startswith('exact')
    return {'method': method, 'samples': None if exact else SAMPLES, 'seed': None if exact else SEED,
        'mean_max_hits': fsum(i*p for i, p in enumerate(pmf)),
        'central95_max_hits_range': [quantile(.025), quantile(.975)],
        'uniform_fraction_at_most_observed': cdf,
        'cdf_mc_standard_error': None if cdf is None or exact else sqrt(cdf*(1-cdf)/SAMPLES),
        'rare_head_probability_estimated_by_simulation': False,
        'assumption': ASSUMPTION,
        'note': '模拟只描述常见命中范围；不以模拟的零头奖次数估计头奖概率。中8及以上不报告模拟分位。'}


def _period_row(period, plan):
    summary = plan['summary']
    reference = max_hits_reference(plan['tickets'], plan['max_hits'])
    gap = None
    if period['status'] == 'settled':
        covered, maximum = summary['covered_winner_count'], plan['max_hits']
        if maximum != max(plan['ticket_hits']) or not 0 <= maximum <= min(10, covered):
            raise ValueError('头奖漏号分解与原命中不一致')
        gap = {'pool_covered_winners': covered, 'best_ticket_hits': maximum,
            'pool_shortfall': max(0, 10-covered),
            'assembly_shortfall': min(10, covered)-maximum,
            'total_shortfall': 10-maximum, 'pool_can_supply_ten': covered >= 10,
            'scope': '开奖后上限分解；不能据此提前选中开奖号或保证换组后中奖。'}
        if gap['pool_shortfall'] + gap['assembly_shortfall'] != plan['distance_to_top']:
            raise ValueError('头奖差值不能完整分解')
    return {'key': plan['key'], 'source_sha256': period['source_sha256'],
        'gap': gap, 'max_hits_reference': reference,
        'distinct_tickets': plan['distinct_tickets'],
        'duplicate_ticket_bets': summary['bets']-plan['distinct_tickets']}


def _prize_components(summary, split, required):
    if split is None:
        if required and summary.get('prize_complete') is True:
            raise ValueError('完整奖额缺少中0与正向命中拆分')
        return None
    if split.get('known') is not True:
        if summary.get('prize_complete') is True:
            raise ValueError('完整奖额缺少中0与正向命中拆分')
        return None
    zero, positive = split['zero_hit_prize'], split['awarded_positive_prize']
    if summary.get('total_prize') is None or zero + positive != summary['total_prize']:
        raise ValueError('累计奖金不能按中0返奖与正向命中奖金拆开')
    return zero, positive, split['only_zero_hit_prize'] is True


def deep_review(report, splits=None):
    periods = [{'issue': p['issue'], 'eligible': p['eligible'], 'status': p['status'],
                'rows': [_period_row(p, r) for r in p['rows']]} for p in report['periods']]
    eligible = sorted((p for p in report['periods'] if p['eligible']), key=lambda p: p['issue'])
    aggregates = []
    if eligible:
        keys = [r['key'] for r in eligible[0]['rows']]
        if any({r['key'] for r in p['rows']} != set(keys) for p in eligible):
            raise ValueError('头奖共同期候选不完整，禁止缺档计零')
        for key in keys:
            trace, balance, peak, drawdown, streak, longest = [], 0., 0., 0., 0, 0
            complete = True
            rows = [next(r for r in p['rows'] if r['key'] == key) for p in eligible]
            for period, row in zip(eligible, rows):
                s = row['summary']
                known = s['prize_complete'] is True and s['net_profit'] is not None
                complete = complete and known
                if known:
                    streak = streak+1 if s['net_profit'] < 0 else 0
                    longest = max(longest, streak)
                else:
                    streak = 0
                if complete:
                    balance += s['net_profit']; peak = max(peak, balance)
                    drawdown = max(drawdown, peak-balance)
                issue_splits = None if splits is None else splits.get(period['issue'], {})
                components = _prize_components(s, None if issue_splits is None else issue_splits.get(key), splits is not None)
                trace.append({'issue': period['issue'], 'source_sha256': period['source_sha256'],
                    'max_hits': row['max_hits'], 'top_bets': row['top_bets'],
                    'cost': s['cost'], 'total_prize': s['total_prize'], 'net_profit': s['net_profit'],
                    'zero_hit_prize': None if components is None else components[0],
                    'awarded_positive_prize': None if components is None else components[1],
                    'cumulative_net': balance if complete else None})
            probabilities = [r['uniform_top_probability'] for r in rows]
            same_probability = max(probabilities)-min(probabilities) < 1e-18
            aggregates.append({'key': key, 'label': rows[0]['label'], 'periods': len(rows),
                'issues': [p['issue'] for p in eligible], 'head_periods': sum(r['has_top'] for r in rows),
                'total_cost': sum(r['summary']['cost'] for r in rows),
                'complete_prize_periods': sum(r['summary']['prize_complete'] is True for r in rows),
                'total_prize': sum(r['summary']['total_prize'] for r in rows) if complete else None,
                'zero_hit_prize': sum(item['zero_hit_prize'] for item in trace) if complete and splits is not None else None,
                'awarded_positive_prize': sum(item['awarded_positive_prize'] for item in trace) if complete and splits is not None else None,
                'only_zero_hit_periods': sum(item['zero_hit_prize'] > 0 and item['awarded_positive_prize'] == 0 for item in trace) if complete and splits is not None else None,
                'net_profit': balance if complete else None, 'maximum_drawdown': drawdown if complete else None,
                'break_even_periods': sum(r['summary']['break_even'] is True for r in rows),
                'positive_break_even_periods': sum(item['awarded_positive_prize'] >= row['summary']['cost'] for item, row in zip(trace, rows)) if complete and splits is not None else None,
                'consolation_break_even_periods': sum(row['summary']['break_even'] is True and item['awarded_positive_prize'] < row['summary']['cost'] for item, row in zip(trace, rows)) if complete and splits is not None else None,
                'longest_known_loss_streak': longest, 'trace': trace,
                'uniform_expected_head_periods': fsum(probabilities),
                'uniform_zero_head_probability': exp(fsum(log1p(-p) for p in probabilities)) if same_probability else None})
    payload = {'schema_version': 1, 'trial_content_sha256': report.get('content_sha256'),
        'periods': periods, 'summaries': aggregates, 'eligible_periods': len(eligible),
        'primary_metric': 'at_least_one_pick10_ticket_hits_10', 'model_replacement_allowed': False,
        'baseline_policy': {'samples': SAMPLES, 'seed': SEED, 'parameter_or_seed_search': False,
            'assumption': ASSUMPTION, 'rare_head_probability_source': 'original_exact_portfolio_probability'},
        'note': '只统计事前校验通过的共同已开奖期；待开奖和排除期不记亏损。'
                '累计奖金、净额和回撤遇未确认奖额时保持未知。'
                '选十中0的固定返奖与正向命中奖金分开累计；缺少拆分时不把未知金额当成0。'
                '只因算进选十中0返奖才回到成本的期，不记成正向回本。'
                '随机命中范围、近失和单期领先不用于挑选模型或种子。'}
    return {**payload, 'content_sha256': digest(payload)}
