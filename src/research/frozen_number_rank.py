"""Compare equally sized prefixes using a fixed chronological replay protocol."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv
from src.frozen_number_rank import POLICY, SIZES, CutoffBandRanker, original_ranking
from src.research.audit import environment_snapshot, history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.statistics import adjust_pvalues, inference

PROTOCOL = {
    'sizes': list(SIZES), 'references': ['original', 'uniform_expectation'],
    'primary_size': 20, 'latest_periods': 400, 'minimum_gain': .2,
    'historical_only': True, 'default_replacement_allowed': False,
}


def evaluate(records, config, trace):
    rows = []
    draws = {record.issue: record for record in records}
    ranker = CutoffBandRanker(config.weight_window)
    for forecast in rolling_forecasts(records, config):
        frozen = ranker.rank(forecast)
        issue = forecast['issue']
        draw = draws[issue].numbers
        original, candidate = original_ranking(forecast), frozen['ranking']
        rows.append({'issue': issue, 'fitted': frozen['coefficients'] is not None, 'sizes': {
            size: {'original': len(draw.intersection(original[:size])),
                   'candidate': len(draw.intersection(candidate[:size])),
                   'swaps': len(set(candidate[:size]).difference(original[:size]))}
            for size in SIZES}})
        trace.write(json.dumps({**frozen, 'original_ranking': original, **rows[-1]}, ensure_ascii=False)+'\n')
        ranker.observe(forecast, draws[issue])
    if len(rows) < 2:
        raise ValueError('冻结排序回放至少需要两期可评估数据')
    keys = [f'top{size}/{reference}' for size in SIZES for reference in PROTOCOL['references']]
    windows = {}
    family = []
    for name, window in (('full', rows), ('latest', rows[-PROTOCOL['latest_periods']:])):
        issues = [r['issue'] for r in window]
        differences = [[r['sizes'][size]['candidate'] - reference for size in SIZES
                        for reference in (r['sizes'][size]['original'], size/4)] for r in window]
        stats = inference(differences, keys, config, issues=issues)['comparisons']
        family.extend(stats.values())
        windows[name] = {'periods': len(window), 'first_issue': issues[0], 'last_issue': issues[-1],
            'fitted_periods': sum(r['fitted'] for r in window), 'comparisons': stats,
            'sizes': {size: {metric: float(np.mean([r['sizes'][size][metric] for r in window]))
                            for metric in ('original', 'candidate', 'swaps')} for size in SIZES}}
    adjusted = adjust_pvalues([c['p_raw'] if c['p_raw'] is not None else 1. for c in family])
    for comparison, p in zip(family, adjusted, strict=True):
        comparison['p_holm_joint'] = p if comparison['p_raw'] is not None else None
    primary = PROTOCOL['primary_size']
    checks = [w['comparisons'][f'top{primary}/{r}'] for w in windows.values() for r in PROTOCOL['references']]
    historical_pass = all(c['effect'] >= PROTOCOL['minimum_gain'] and c['ci95'] and c['ci95'][0] > 0
                          and c['p_holm_joint'] is not None and c['p_holm_joint'] < .05 for c in checks)
    return {'policy': POLICY, 'protocol': PROTOCOL, 'config': config.to_dict(),
            'history_count': len(records), 'history_sha256': history_digest(records),
            'joint_comparisons': len(family), 'windows': windows, 'historical_pass': historical_pass,
            'default_replacement_allowed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = ResearchConfig()
    records = load_from_csv(args.history)
    args.output.mkdir(parents=True)
    (args.output/'input-history.csv').write_bytes(args.history.read_bytes())
    write_new(args.output/'protocol.json', {'policy': POLICY, 'protocol': PROTOCOL,
        'config': config.to_dict(), 'history_sha256': history_digest(records),
        'source': source_snapshot(), 'environment': environment_snapshot()})
    with gzip.open(args.output/'trace.jsonl.gz', 'wt', encoding='utf-8') as trace:
        report = evaluate(records, config, trace)
    write_new(args.output/'report.json', report)
    print(json.dumps({'windows': {name: w['sizes'] for name, w in report['windows'].items()},
                      'historical_pass': report['historical_pass']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
