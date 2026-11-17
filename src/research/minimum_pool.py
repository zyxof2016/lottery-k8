"""Minimum-prefix research for every original algorithm, with immutable controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from src.fetcher import load_from_csv, next_issue
from src.minimum_pool import POLICY, TARGETS, uniform_size
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.statistics import adjust_pvalues, inference


def required_prefixes(matrix, records, issues):
    draws = {r.issue: sorted(r.numbers) for r in records}
    indices = [i for i, issue in enumerate(issues) if issue in draws]
    positions = np.argsort(matrix[indices], axis=-1)+1
    winners = np.asarray([draws[issues[i]] for i in indices])[:, None, :]-1
    ranks = np.sort(np.take_along_axis(positions, winners, axis=-1), axis=-1)
    return ranks[:, :, np.asarray(TARGETS)-1], indices


def calibration_sizes(needs, probability=POLICY['default_coverage'], limit=POLICY['default_pool_limit']):
    """Each row is sized with preceding labels only, across all algorithms."""
    values = np.asarray(needs)
    if values.ndim != 3 or values.shape[2] != len(TARGETS):
        raise ValueError('最小池校准需要逐期、逐算法的四种覆盖前缀')
    if (not np.issubdtype(values.dtype, np.integer) or np.any(values < np.asarray(TARGETS))
            or np.any(values > 80)):
        raise ValueError('最小池校准前缀必须是目标个数至80之间的整数')
    sizes = np.empty_like(values)
    for t in range(len(values)):
        start = max(0, t-POLICY['calibration_window'])
        count = t-start
        if count < POLICY['minimum_calibration_periods']:
            sizes[t] = [uniform_size(k, probability) for k in TARGETS]
        else:
            order = int(np.ceil((count+1)*probability))-1
            sizes[t] = (np.partition(values[start:t], order, axis=0)[order]
                        if order < count else 80)
    return np.minimum(sizes, limit)


def fixed_pool_hits(matrix, records, issues):
    draws = {r.issue: r.numbers for r in records}
    indices = [i for i, issue in enumerate(issues) if issue in draws]
    drawn = np.asarray([[n in draws[issues[i]] for n in range(1, 81)] for i in indices])
    hit_by_rank = np.take_along_axis(drawn[:, None, :], matrix[indices].astype(int)-1, axis=-1)
    cumulative = hit_by_rank.cumsum(axis=-1)
    return {k: cumulative[:, :, k-1] for k in (10, 20, 30, 40)}


def compare(original, candidate, records, issues, algorithms, config):
    from src.rank_coverage import label
    original_need, indices = required_prefixes(original, records, issues)
    candidate_need, other_indices = required_prefixes(candidate, records, issues)
    original_hits = fixed_pool_hits(original, records, issues)
    candidate_hits = fixed_pool_hits(candidate, records, issues)
    if indices != other_indices or len(indices) < 2:
        raise ValueError('最小池评估至少需要两个共同已开奖期')
    settled = [issues[i] for i in indices]
    count = len(settled)
    width = min(400, count)
    uniform = original_hits[20][:, algorithms.index('uniform')]
    theoretical = 5.
    keys, columns = [], []
    for j, name in enumerate(algorithms):
        for ref, values in (('parent', original_hits[20][:, j]),
                            ('uniform', uniform), ('theory', np.full(count, theoretical))):
            keys.append(name+'/'+ref)
            columns.append(candidate_hits[20][:, j]-values)
    data = np.asarray(columns).T
    stats = {name: inference(data[subset], keys, config, issues=settled[subset])
             for name, subset in (('full', slice(None)), ('recent400', slice(-width, None)))}
    comparisons = [row for window in stats.values() for row in window['comparisons'].values()]
    adjusted = adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1. for r in comparisons])
    for row, p in zip(comparisons, adjusted, strict=True):
        row['p_holm_joint'] = p if row['p_raw'] is not None else None
    calibrated = (calibration_sizes(original_need), calibration_sizes(candidate_need))
    blocks = np.array_split(np.arange(count), min(4, count))
    result = {}
    for j, name in enumerate(algorithms):
        entry = {'label': label(name), 'windows': {}}
        reasons = []
        for window, subset in (('full', slice(None)), ('recent400', slice(-width, None))):
            base, proposed = original_need[subset, j], candidate_need[subset, j]
            summaries = {}
            for kind, values, sizes in (('original', base, calibrated[0][subset, j]),
                                        ('candidate', proposed, calibrated[1][subset, j])):
                summaries[kind] = {str(k): {'mean_prefix': float(values[:, c].mean()),
                    'median_prefix': float(np.median(values[:, c])),
                    'p90_prefix': float(np.percentile(values[:, c], 90)),
                    'mean_pool_size': float(sizes[:, c].mean()),
                    'realized_coverage': float((values[:, c] <= sizes[:, c]).mean()),
                    'missed_periods': int((values[:, c] > sizes[:, c]).sum())}
                    for c, k in enumerate(TARGETS)}
            fixed = {kind: {str(k): {'mean_hits': float(hits[k][subset, j].mean()),
                        'hit_density': float(hits[k][subset, j].mean()/k),
                        'at_least5_rate': float((hits[k][subset, j] >= 5).mean()),
                        'at_least10_rate': float((hits[k][subset, j] >= 10).mean())}
                        for k in (10, 20, 30, 40)}
                     for kind, hits in (('original', original_hits), ('candidate', candidate_hits))}
            entry['windows'][window] = {'periods': len(base), **summaries, 'fixed_pools': fixed,
                'mean_prefix_gain': {str(k): float((base[:, c]-proposed[:, c]).mean())
                                     for c, k in enumerate(TARGETS)}}
            for ref in ('parent', 'uniform', 'theory'):
                row = stats[window]['comparisons'][name+'/'+ref]
                if not (row['effect'] >= POLICY['minimum_hit_gain'] and row['ci95']
                        and row['ci95'][0] > 0 and row['p_holm_joint'] is not None
                        and row['p_holm_joint'] < .05):
                    reasons.append(window+'/'+ref+': same-20-number hit gain / interval / Holm gate failed')
            if any(fixed['candidate'][str(k)]['mean_hits']-fixed['original'][str(k)]['mean_hits'] < -.2
                   for k in (10, 30)):
                reasons.append(window+': secondary small-pool hits worsen by more than .2 numbers')
        gains = candidate_hits[20][:, j]-original_hits[20][:, j]
        entry['chronological_blocks'] = [float(gains[b].mean()) for b in blocks]
        if count < 400:
            reasons.append('Fewer than 400 settled evaluation periods')
        if any(value <= 0 for value in entry['chronological_blocks']):
            reasons.append('Gain is not positive in every chronological block')
        entry['gate'] = {'historical_pass': not reasons, 'reasons': reasons,
                         'default_replacement_allowed': False, 'future_confirmation_required': True}
        result[name] = entry
    return {'policy': dict(POLICY), 'periods': count, 'first_issue': settled[0], 'last_issue': settled[-1],
            'algorithms': result, 'inference': stats, 'joint_family_size': len(comparisons),
            'reference_coverage': POLICY['default_coverage'],
            'reference_pool_limit': POLICY['default_pool_limit'],
            'default_replacement_allowed': False,
            'scope': 'causal_historical_reconstruction_not_frozen_recommendations',
            'limitations': [f'Maximize hits and density within the same small pool; all {len(algorithms)} parents remain controls.',
                'Primary full/recent comparisons share one Holm family; secondary targets are descriptive.',
                'Pool sizes use only preceding labels. Historical coverage targets are not next-draw guarantees.',
                'All history is exploratory; a passed historical gate still requires future confirmation.']}


def collect(records, config, *, trace_path=None, baseline=None, future_issue=None):
    from src.rank_coverage import ALGORITHMS, rankings
    frames = []
    original, candidate, issues, cutoffs, audits = [], [], [], [], []
    previous, previous_matrix = baseline if baseline is not None else (None, None)
    if previous and json.dumps(previous['config'], sort_keys=True) != json.dumps(config.to_dict(), sort_keys=True):
        raise ValueError('原排序对照使用了不同的研究配置')
    previous_indices = {issue: i for i, issue in enumerate(previous['issues'])} if previous else {}
    checked = 0
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    try:
        for issue, cutoff, orders in rankings(records, config, future_issue=future_issue or next_issue(records),
                                              minimum_audit=frames.append):
            frame = frames.pop()
            if frame['issue'] != issue or frame['data_cutoff'] != cutoff:
                raise ValueError('最小池修正与原排名的期号或截止不一致')
            if previous:
                if issue not in previous_indices:
                    raise ValueError('原排名对照缺少期号')
                for j, name in enumerate(previous['algorithms']):
                    if orders[name] != previous_matrix[previous_indices[issue], j].tolist():
                        raise ValueError('原算法排序发生变化: '+issue+'/'+name)
                    checked += 1
            issues.append(issue); cutoffs.append(cutoff)
            original.append([orders[name] for name in ALGORITHMS])
            candidate.append([frame['rankings'][name] for name in ALGORITHMS])
            audits.append({k: frame[k] for k in ('issue', 'data_cutoff', 'training_periods',
                'training_first_issue', 'training_cutoff', 'refit_issue', 'fallback', 'fallback_reason', 'iterations')})
            if trace:
                trace.write(json.dumps({'original_rankings': orders, 'candidate': frame},
                                       separators=(',', ':'), allow_nan=False)+'\n')
    finally:
        if trace:
            trace.close()
    return {'issues': issues, 'data_cutoffs': cutoffs, 'algorithms': list(ALGORITHMS),
            'original': np.asarray(original, dtype=np.uint8), 'candidate': np.asarray(candidate, dtype=np.uint8),
            'training_audit': audits, 'original_rankings_checked': checked}


def evaluate(records, config, output, *, baseline=None):
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/'preflight.json', {'policy': POLICY, 'config': config.to_dict(),
        'source': source_snapshot(), 'history_sha256': history_digest(records),
        'primary_metric': POLICY['primary_metric'], 'seed_search': False,
        'note': 'Written before this historical replay, not an independent future preregistration.'})
    trace = output/'trace.jsonl.gz'
    collected = collect(records, config, trace_path=trace, baseline=baseline)
    report = compare(collected['original'], collected['candidate'], records, collected['issues'],
                     collected['algorithms'], config)
    report.update(config=config.to_dict(), history_sha256=history_digest(records),
                  original_rankings_checked=collected['original_rankings_checked'],
                  all_original_rankings_unchanged=baseline is not None,
                  fallback_predictions=sum(a['fallback'] for a in collected['training_audit']),
                  trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
    envelope = write_new(output/'report.json', report)
    np.save(output/'original-rankings.npy', collected.pop('original'))
    np.save(output/'candidate-rankings.npy', collected.pop('candidate'))
    write_new(output/'rankings-meta.json', collected)
    print(json.dumps({'sha256': envelope['sha256'], 'periods': report['periods'],
        'original_rankings_checked': report['original_rankings_checked'],
        'passed': [name for name, row in report['algorithms'].items() if row['gate']['historical_pass']],
        'fallback_predictions': report['fallback_predictions'],
        'joint_family_size': report['joint_family_size']}, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-meta', type=Path)
    parser.add_argument('--baseline-matrix', type=Path)
    args = parser.parse_args()
    baseline = None
    if bool(args.baseline_meta) != bool(args.baseline_matrix):
        raise ValueError('原排序元数据和矩阵必须同时提供')
    if args.baseline_meta:
        meta = json.loads(args.baseline_meta.read_text())
        if meta['history_sha256'] != hashlib.sha256(args.history.read_bytes()).hexdigest():
            raise ValueError('原排序与候选须使用相同输入历史')
        baseline = meta, np.load(args.baseline_matrix)
    evaluate(load_from_csv(args.history), ResearchConfig(), args.output, baseline=baseline)
    shutil.copyfile(args.history, args.output/'input-history.csv')


if __name__ == '__main__':
    main()
