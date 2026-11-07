"""Fixed 11-number, 22-yuan comparison; historical research, not a new tip.

The targeted fusion learns expert weights against Top11 instead of Top30.
Every candidate is predicted before the current draw enters either learner.
No production model, seed, frozen archive or betting allocation is modified.
"""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
from math import comb
from pathlib import Path
import shutil

import numpy as np

from src.compound11 import return_tickets
from src.fetcher import load_from_csv
from src.optimizer import _deterministic_permutation, generate_optimized_portfolio
from src.play_math import settle_tickets
from src.research.audit import environment_snapshot, history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.number_accuracy import candidate_forecasts
from src.research.statistics import adjust_pvalues, inference

CANDIDATES = ('fusion_top11', 'fusion_original', 'marginal_eb',
              'pooled_logistic', 'transition_ridge')
BASELINES = ('original_fixed', 'original_per_issue')
LABELS = {'original_fixed': '原11号池·守号', 'original_per_issue': '原11号池·按期换号',
          'fusion_original': '原融合前11号', 'fusion_top11': '针对11号覆盖训练的融合',
          'marginal_eb': '长期频率收缩', 'pooled_logistic': '多窗口逻辑回归',
          'transition_ridge': '相邻期条件模型'}
METRICS = ('pool_hits', 'at_least5', 'at_least6')
PROTOCOL = {
    'version': 1, 'scope': 'retrospective_exploratory_not_untouched_confirmation',
    'candidates': list(CANDIDATES), 'baselines': list(BASELINES),
    'pool_size': 11, 'pick_n': 10, 'bets': 11, 'cost': 22,
    'allocation': [8, 1, 1, 1], 'primary_metric': 'pool_hits',
    'secondary_metrics': ['at_least5', 'at_least6'],
    'minimum_effect_numbers': .2, 'final_segment_periods': 400,
    'targeted_fusion': 'Same experts, windows, shrinkage and refit schedule; train Top11 hit lift.',
    'selection': 'All five candidates fixed before execution; no seed or parameter search.',
    'comparison_family': 'All candidates x three metrics x fixed/per-issue/uniform references x two time windows; joint Holm.',
    'allocation_control': 'Same sorted-pool omission permutation as the existing per-issue return portfolio; no outcome-driven omission.',
    'default_replacement_allowed': False, 'future_confirmation_required': True,
}


def uniform_reference():
    pmf = [comb(11, h)*comb(69, 20-h)/comb(80, 20) for h in range(12)]
    return {'assumption': '均匀且独立的20/80开奖；不是模型置信度',
            'pool_size': 11, 'pool_hits': 2.75, 'pool_precision': .25,
            'draw_recall': 11/80, 'maximum_draw_recall': 11/20,
            'at_least5': sum(pmf[5:]), 'at_least6': sum(pmf[6:]),
            'zero_hits': pmf[0], 'pool_hit_pmf': pmf}


def pool_tickets(pool, issue, seed):
    """Change only membership: keep the established allocation and tie rule."""
    values = sorted(pool)
    if (len(values) != 11 or len(set(values)) != 11
            or any(type(n) is not int or not 1 <= n <= 80 for n in values)):
        raise ValueError('11号覆盖比较须为11个不同的有效号码')
    order = _deterministic_permutation(f'compound11_return:{seed}:{issue}', 11)
    return return_tickets([values[i-1] for i in order])


def forecasts(records, config):
    target = replace(config, top_k=11, rescue_slots=0, pick_n=10, tickets=11)
    for (original, candidates), focused in zip(candidate_forecasts(records, config),
                                               rolling_forecasts(records, target), strict=True):
        if (original['issue'] != focused['issue']
                or original['data_cutoff'] != focused['data_cutoff']):
            raise ValueError('同一期的历史截止须一致')
        rankings = {'fusion_top11': focused['variants']['fusion_adaptive']['fusion_ranking'],
                    'fusion_original': original['variants']['fusion_adaptive']['fusion_ranking'],
                    **{name: row['ranking'] for name, row in candidates['models'].items()}}
        issue = original['issue']
        tickets = {name: pool_tickets(rankings[name][:11], issue, config.seed) for name in CANDIDATES}
        for name in BASELINES:
            tickets[name] = generate_optimized_portfolio(issue, config.seed, 'compound11_return',
                                                        per_issue=name == 'original_per_issue')[1]
        yield {'issue': issue, 'data_cutoff': original['data_cutoff'],
               'history_count': original['history_count'], 'rankings': rankings,
               'weight_training_cutoff': original['weight_training_cutoff'],
               'targeted_weight_training_cutoff': focused['weight_training_cutoff'],
               'targeted_weights': focused['variants']['fusion_adaptive']['weights'],
               'candidate_training': {k: v for k, v in candidates.items() if k != 'models'},
               'tickets': tickets}


def observation(tickets, draw, issue, original_pool):
    pool = {n for ticket in tickets for n in ticket}
    if len(pool) != 11 or len(tickets) != 11:
        raise ValueError('每个候选必须同为11号、11注、22元')
    result = settle_tickets(10, draw, tickets, issue=issue)
    hits = len(pool & draw)
    return {'pool_hits': hits, 'pool_precision': hits/11, 'draw_recall': hits/20,
            'at_least5': int(hits >= 5), 'at_least6': int(hits >= 6),
            'zero_hits': int(hits == 0), 'fixed_break_even': int(result['prize_fixed'] >= 22),
            'fixed_profitable': int(result['prize_fixed'] > 22),
            'positive_hit_break_even': int(hits > 0 and result['prize_fixed'] >= 22),
            'any_prize': int(result['hit_any']), 'fixed_prize': result['prize_fixed'],
            'fixed_net': result['prize_fixed']-22, 'top_prize': int(result['hit_top']),
            'added_winners': len((pool-original_pool) & draw),
            'dropped_winners': len((original_pool-pool) & draw)}


def summary(rows, issues):
    return {'periods': len(rows), 'first_issue': issues[0], 'last_issue': issues[-1],
            **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
            'total_cost': 22*len(rows), 'total_fixed_prize': sum(r['fixed_prize'] for r in rows),
            'total_fixed_net': sum(r['fixed_net'] for r in rows),
            'pool_hit_counts': {str(h): sum(r['pool_hits'] == h for r in rows) for h in range(12)},
            'break_even_count': sum(r['fixed_break_even'] for r in rows)}


def comparison_keys():
    return [f'{name}/{metric}/minus_{ref}' for name in CANDIDATES for metric in METRICS
            for ref in (*BASELINES, 'uniform_expectation')]


def evaluate(records, config=ResearchConfig(), trace_path=None, progress=None):
    issues, differences = [], []
    series = {name: [] for name in (*BASELINES, *CANDIDATES)}
    by_issue = {r.issue: r for r in records}
    theoretical = uniform_reference()
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    try:
        for forecast in forecasts(records, config):
            # Current labels are only read after both independent learners yield.
            issue = forecast['issue']
            draw = by_issue[issue].numbers
            base = {n for ticket in forecast['tickets']['original_fixed'] for n in ticket}
            observed = {name: observation(tickets, draw, issue, base)
                        for name, tickets in forecast['tickets'].items()}
            differences.append([observed[name][metric] - (theoretical[metric] if ref == 'uniform_expectation'
                                else observed[ref][metric]) for name in CANDIDATES for metric in METRICS
                                for ref in (*BASELINES, 'uniform_expectation')])
            for name, row in observed.items():
                series[name].append(row)
            issues.append(issue)
            if trace:
                trace.write(json.dumps({**forecast, 'draw_numbers': sorted(draw), 'observations': observed},
                                       separators=(',', ':'), allow_nan=False)+'\n')
            if progress and len(issues) % 200 == 0:
                progress(len(issues))
    finally:
        if trace:
            trace.close()
    if len(issues) < 2:
        raise ValueError('至少需要两期可评估开奖')
    split = max(1, len(issues)-min(PROTOCOL['final_segment_periods'], max(1, len(issues)//5)))
    stats_config = replace(config, top_k=11, rescue_slots=0, pick_n=10, tickets=11)
    keys = comparison_keys()
    stats = inference(differences, keys, stats_config, issues=issues)
    final = inference(differences[split:], keys, stats_config, issues=issues[split:])
    comparisons = [*stats['comparisons'].values(), *final['comparisons'].values()]
    for row, p in zip(comparisons, adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1.
                                                  for r in comparisons]), strict=True):
        row['p_holm_joint'] = p if row['p_raw'] is not None else None
    blocks = np.array_split(np.arange(len(issues)), min(config.stability_blocks, len(issues)))
    strategies = {name: {'label': LABELS[name], 'full': summary(rows, issues),
                        'final_segment': summary(rows[split:], issues[split:]),
                        'recent120': summary(rows[-120:], issues[-120:]),
                        'stability': [summary([rows[int(i)] for i in b], [issues[int(i)] for i in b])
                                      for b in blocks]} for name, rows in series.items()}
    gates = {}
    for name in CANDIDATES:
        checks = [stage['comparisons'][f'{name}/pool_hits/minus_{ref}']
                  for stage in (stats, final) for ref in ('original_fixed', 'uniform_expectation')]
        reasons = []
        if not all(c['effect'] >= PROTOCOL['minimum_effect_numbers'] and c['ci95'] and c['ci95'][0] > 0
                   and c['p_holm_joint'] is not None and c['p_holm_joint'] < .05 for c in checks):
            reasons.append('全量及末段未同时通过对原守号和均匀期望的效应、区间及联合Holm门槛')
        if any(block['pool_hits'] <= max(2.75, base['pool_hits'])
               for block, base in zip(strategies[name]['stability'], strategies['original_fixed']['stability'])):
            reasons.append('各时间分块的改善方向不一致')
        gates[name] = {'historical_pass': not reasons, 'default_replacement_allowed': False,
                       'reasons': reasons or ['通过历史探索门槛，仍需未来独立确认']}
    return {'schema_version': 1, 'protocol': dict(PROTOCOL), 'config': config.to_dict(),
            'inference_config': stats_config.to_dict(), 'uniform_reference': theoretical,
            'history_sha256': history_digest(records), 'history_count': len(records),
            'periods': len(issues), 'first_issue': issues[0], 'last_issue': issues[-1],
            'final_segment_first_issue': issues[split], 'final_segment_periods': len(issues)-split,
            'strategies': strategies, 'inference': stats, 'final_segment_inference': final,
            'joint_comparison_count': len(comparisons), 'gates': gates,
            'historically_qualified_models': [n for n, g in gates.items() if g['historical_pass']],
            'default_replacement_allowed': False,
            'limitations': ['全部历史已用于既往研究；按时间回放不等于未探索留出，更不是未来确认。',
                '每个候选固定11号、11注、22元；覆盖数与每注中奖、回本及盈利分别统计。',
                '比较以开奖期为单位，联合校正90项；不补偿以前开展的其它试验。',
                '当前开奖只在预测交付后进入训练；没有搜索种子或按末段成绩重调参数。',
                '固定奖金按对应期基础奖表计算，不含浮动奖、额外派奖及限赔，收益仅作历史描述。',
                '11号池平均覆盖2.75个开奖号、覆盖率13.75%为均匀基线，不是预测保证。',
                '历史研究票组不是这些期当时实际推荐或购买的票组；默认模型不会按历史最高分自动替换。']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text()) if args.settings else {}
    config = ResearchConfig(**settings.get('research', {}))
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.history, args.output/'input-history.csv')
    records = load_from_csv(args.output/'input-history.csv')
    inputs = {'source': source_snapshot(), 'environment': environment_snapshot(),
              'history_sha256': history_digest(records), 'config': config.to_dict()}
    write_new(args.output/'protocol-before-run.json', {'protocol': PROTOCOL, **inputs,
        'note': '本地运行前保存，非历史数据探索前预登记，也不冒充独立签署。'})
    trace = args.output/'trace-v1.jsonl.gz'
    report = evaluate(records, config, trace, lambda n: print(json.dumps({'processed': n}), flush=True))
    report.update(inputs, trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
    envelope = write_new(args.output/'report-v1.json', report)
    print(json.dumps({'sha256': envelope['sha256'], 'periods': report['periods'],
                      'qualified': report['historically_qualified_models'],
                      'full': {n: s['full']['pool_hits'] for n, s in report['strategies'].items()},
                      'final': {n: s['final_segment']['pool_hits'] for n, s in report['strategies'].items()}},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
