"""One fixed cover-all candidate. Causal replay, no replacement of frozen pools."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.cover_rank import POLICY
from src.fetcher import load_from_csv, next_issue
from src.rank_coverage import rankings
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.rank_focus import observations
from src.research.statistics import adjust_pvalues, inference

NAMES = ('cover_rank', 'fusion_adaptive', 'pairwise_rank', 'ridge_rank', 'uniform')
METRICS = ('top10_hits', 'top20_hits', 'top30_hits', 'top40_hits', 'mean_rank_gain', 'all20_prefix_gain')
REFERENCES = NAMES[1:]


def evaluate(records, config, trace_path=None, baseline=None):
    by_issue = {r.issue: r for r in records}
    series = {name: [] for name in NAMES}
    issues, candidates, differences = [], [], []
    keys = [ref + '/' + metric for ref in REFERENCES for metric in METRICS]
    previous_checked = 0
    previous, matrix = baseline if baseline is not None else (None, None)
    old_index = {issue: i for i, issue in enumerate(previous['issues'])} if previous else {}
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    pending = None
    try:
        for issue, cutoff, orders in rankings(records, config, future_issue=next_issue(records), cover_audit=candidates.append):
            candidate = candidates[-1]
            if (cutoff >= issue or candidate['data_cutoff'] != cutoff
                    or (candidate['training_cutoff'] and candidate['training_cutoff'] >= issue)):
                raise ValueError('候选训练包含未来标签')
            if previous:
                if issue not in old_index:
                    raise ValueError('原排序缓存缺少期号 ' + issue)
                for j, name in enumerate(previous['algorithms']):
                    if orders[name] != matrix[old_index[issue], j].tolist():
                        raise ValueError('原算法排名发生变化: ' + issue + '/' + name)
                    previous_checked += 1
            if issue not in by_issue:
                pending = candidate
                continue
            observed = {name: observations(orders[name], by_issue[issue].numbers) for name in NAMES}
            for row in observed.values():
                row['all20_prefix_gain'] = 20 * 81 / 21 - row['minimum_prefix_for_all']
            for name in NAMES:
                series[name].append(observed[name])
            differences.append([observed['cover_rank'][metric] - observed[ref][metric]
                                for ref in REFERENCES for metric in METRICS])
            issues.append(issue)
            if trace:
                trace.write(json.dumps({'issue': issue, 'data_cutoff': cutoff, 'candidate': candidate,
                    'rankings': {name: orders[name] for name in NAMES},
                    'draw_numbers': sorted(by_issue[issue].numbers), 'observations': observed},
                    ensure_ascii=False, separators=(',', ':')) + '\n')
    finally:
        if trace:
            trace.close()
    if not issues:
        raise ValueError('没有可评估的滚动期')
    width = min(400, len(issues))
    windows = {'full': slice(None), 'recent400': slice(-width, None)}
    stats, joint_keys, raw = {}, [], []
    for window, subset in windows.items():
        stats[window] = inference(np.asarray(differences)[subset], keys, config, issues=issues[subset])
        for key, item in stats[window]['comparisons'].items():
            joint_keys.append(window + '/' + key)
            raw.append(item['p_raw'] if item['p_raw'] is not None else 1.)
    joint = dict(zip(joint_keys, adjust_pvalues(raw)))
    for window in stats:
        for key, item in stats[window]['comparisons'].items():
            item['p_holm_joint'] = joint[window + '/' + key] if item['p_raw'] is not None else None
    blocks = np.array_split(np.arange(len(issues)), min(4, len(issues)))

    def mean(rows):
        return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    summaries = {name: {'full': mean(rows), 'recent400': mean(rows[-width:]),
        'blocks': [{'first_issue': issues[int(block[0])], 'last_issue': issues[int(block[-1])],
                    'periods': len(block), **mean([rows[int(i)] for i in block])} for block in blocks]}
        for name, rows in series.items()}
    reasons = []
    if len(issues) < 400:
        reasons.append('评估期少于400')
    for ref in REFERENCES:
        for window in stats:
            item = stats[window]['comparisons'][ref + '/all20_prefix_gain']
            if not (item['effect'] >= POLICY['minimum_effect_balls'] and item['ci95'] and item['ci95'][0] > 0
                    and item['p_holm_joint'] is not None and item['p_holm_joint'] < .05):
                reasons.append(window + '/' + ref + ': 全覆盖池未达到少用1个号码、区间下限为正和联合Holm门槛')
        if any(left['minimum_prefix_for_all'] >= right['minimum_prefix_for_all']
               for left, right in zip(summaries['cover_rank']['blocks'], summaries[ref]['blocks'])):
            reasons.append(ref + ': 时间分块的全覆盖池没有一致更短')
    return {'schema_version': 1, 'mode': 'retrospective_exploratory_not_future_confirmation',
        'policy': dict(POLICY), 'config': config.to_dict(), 'source': source_snapshot(),
        'history_sha256': history_digest(records), 'periods': len(issues),
        'first_issue': issues[0], 'last_issue': issues[-1], 'strategies': summaries,
        'inference': stats, 'joint_family': joint_keys, 'joint_family_size': len(joint_keys),
        'original_algorithm_rankings_checked': previous_checked,
        'all_original_rankings_unchanged': previous is not None and previous_checked > 0,
        'fallback_predictions': sum(item['fallback'] for item in candidates), 'next_candidate': pending,
        'gate': {'historical_pass': not reasons, 'default_replacement_allowed': False,
                 'future_confirmation_required': True, 'reasons': reasons},
        'limitations': ['单一固定候选，不搜索种子、训练窗、温度或正则。',
            '当期开奖只在预测交付之后进入训练。损失突出最难排前的开出号，但损失不是开奖后的整数前缀。',
            '全量与末400期共48项比较共用一个Holm族。末400期仍是已见历史，不是未接触的未来留出。',
            '排序信号不是校准概率，不保证20个开奖号进入短前缀，也不提高头奖概率。']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-meta', type=Path)
    parser.add_argument('--baseline-matrix', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = None
    if args.baseline_meta:
        meta = json.loads(args.baseline_meta.read_text())
        if meta['history_sha256'] != hashlib.sha256(args.history.read_bytes()).hexdigest():
            raise ValueError('原排序缓存使用的开奖历史不同')
        baseline = meta, np.load(args.baseline_matrix)
    from datetime import datetime, timezone
    preflight = {'created_before_run': datetime.now(timezone.utc).isoformat(), 'policy': POLICY,
        'config': ResearchConfig().to_dict(), 'source': source_snapshot(),
        'input_sha256': hashlib.sha256(args.history.read_bytes()).hexdigest(),
        'primary_metric': 'minimum_prefix_for_all', 'minimum_effect_balls': POLICY['minimum_effect_balls'],
        'comparators': REFERENCES, 'joint_family_size': 48,
        'holdout_note': '末400期是已见历史，不是未接触的未来测试'}
    write_new(args.output / 'preflight.json', preflight)
    trace = args.output / 'trace.jsonl.gz'
    report = evaluate(load_from_csv(args.history), ResearchConfig(), trace, baseline)
    report['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope = write_new(args.output / 'report.json', report)
    print(json.dumps({'sha256': envelope['sha256'], 'periods': report['periods'],
        'strategies': {name: {'full_prefix': value['full']['minimum_prefix_for_all'],
                              'full_top20': value['full']['top20_hits']}
                       for name, value in report['strategies'].items()},
        'gate': report['gate'],
        'original_algorithm_rankings_checked': report['original_algorithm_rankings_checked'],
        'fallback_predictions': report['fallback_predictions']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
