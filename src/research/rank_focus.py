"""One fixed causal ranking candidate; exhaustive paired comparisons, no winner search."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv
from src.pool_cover import pool_orders
from src.rank_focus import POLICY, rank_diagnostics, rolling_rank_forecasts
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.statistics import inference

METRICS = ('top10_hits', 'top20_hits', 'top30_hits', 'top40_hits', 'mean_rank_gain')
PAIRS = (('candidate_minus_fusion', 'ridge', 'fusion'), ('candidate_minus_uniform', 'ridge', 'uniform'),
         ('fusion_minus_uniform', 'fusion', 'uniform'))


def observations(ranking, draw):
    review = rank_diagnostics(ranking, draw)
    return {**{f'top{entry["k"]}_hits': entry['hits'] for entry in review['top_k']},
        'mean_winning_rank': review['mean_winning_rank'], 'mean_rank_gain': 40.5-review['mean_winning_rank'],
        'minimum_prefix_for_all': review['minimum_prefix_for_all'], 'rank_span': review['rank_span']}


def evaluate(records, config, trace_path=None):
    series = {name: [] for name in ('fusion', 'ridge', 'uniform')}
    keys = [f'{pair}/{metric}' for pair, _, _ in PAIRS for metric in METRICS]
    differences = []; issues = []; cutoffs = []; draw_by_issue = {r.issue: r for r in records}
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    try:
        for forecast, candidate in rolling_rank_forecasts(records, config):
            issue = forecast['issue']; draw = draw_by_issue[issue].numbers
            if forecast['data_cutoff'] >= issue or (candidate['training_cutoff'] and candidate['training_cutoff'] >= issue):
                raise ValueError('排序评估存在前视数据')
            orders = pool_orders(forecast, config.seed)
            rankings = {'fusion': orders['model'], 'ridge': candidate['ranking'], 'uniform': orders['uniform']}
            observed = {name: observations(ranking, draw) for name, ranking in rankings.items()}
            for name in series: series[name].append(observed[name])
            differences.append([observed[a][metric]-observed[b][metric] for _, a, b in PAIRS for metric in METRICS])
            issues.append(issue); cutoffs.append(candidate['training_cutoff'])
            if trace:
                trace.write(json.dumps({'issue': issue, 'data_cutoff': forecast['data_cutoff'],
                    'weight_training_cutoff': forecast['weight_training_cutoff'], 'candidate': candidate,
                    'draw_numbers': sorted(draw), 'rankings': rankings, 'observations': observed}, separators=(',', ':'))+'\n')
    finally:
        if trace: trace.close()
    if not issues: raise ValueError('没有可评估的滚动样本外期数')
    stats = inference(differences, keys, config, issues=issues)
    blocks = np.array_split(np.arange(len(issues)), min(config.stability_blocks, len(issues)))
    def mean(rows): return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    summaries = {name: {'mean': mean(rows), 'recent120': mean(rows[-120:]),
        'stability': [{'first_issue': issues[int(b[0])], 'last_issue': issues[int(b[-1])], 'periods': len(b),
            **mean([rows[int(i)] for i in b])} for b in blocks]} for name, rows in series.items()}
    reasons = []
    for pair in ('candidate_minus_fusion', 'candidate_minus_uniform'):
        item = stats['comparisons'][pair+'/top20_hits']
        if not (item['p_holm'] is not None and item['p_holm'] < .05 and item['ci95'] and item['ci95'][0] > 0
                and item['effect'] >= POLICY['minimum_effect']):
            reasons.append(pair+'：Top20未达到预先固定的效应、区间及Holm显著性门槛')
        a, b = ('ridge', 'fusion' if pair.endswith('fusion') else 'uniform')
        if any(x['top20_hits'] <= y['top20_hits'] for x, y in zip(summaries[a]['stability'], summaries[b]['stability'])):
            reasons.append(pair+'：时间分块方向不一致')
    return {'schema_version': 1, 'mode': 'retrospective_exploratory', 'policy': dict(POLICY), 'config': config.to_dict(),
        'source': source_snapshot(), 'history_sha256': history_digest(records), 'periods': len(issues),
        'first_issue': issues[0], 'last_issue': issues[-1], 'strategies': summaries, 'inference': stats,
        'gate': {'historical_pass': not reasons, 'default_replacement_allowed': False,
            'prospective_confirmation_required': True, 'reasons': reasons or ['历史门槛通过，仍须开奖前未来确认']},
        'uniform_reference': {'top10_hits': 2.5, 'top20_hits': 5., 'top30_hits': 7.5, 'top40_hits': 10., 'mean_winning_rank': 40.5},
        'cutoffs_verified': True, 'last_training_cutoff': cutoffs[-1],
        'limitations': ['单一固定候选，不搜索种子、训练窗或正则强度；每期标签在预测交付后才入训练。',
            '以开奖期为推断单位，80个号码不是80个独立样本；全部15项配对比较统一Holm校正。',
            '历史已被探索；严格滚动不等于预注册未来确认，不自动替换现有推荐。',
            '系数可正可负，信号是正则化排名证据，未经概率校准；不保证开奖号集中或单注中奖。']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output/'trace-v1.jsonl.gz'
    report = evaluate(load_from_csv(args.history), ResearchConfig(), trace)
    report['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope = write_new(args.output/'report-v1.json', report)
    print(json.dumps({'periods': report['periods'], 'strategies': {name: value['mean'] for name, value in report['strategies'].items()},
        'gate': report['gate'], 'primary': {key: value for key, value in report['inference']['comparisons'].items() if key.endswith('/top20_hits')}, 'sha256': envelope['sha256']}, ensure_ascii=False))


if __name__ == '__main__': main()
