"""Draw-unit OOS evaluation of three fixed number-prediction candidates.

Historical replay is exploratory, even with a chronological final segment.
No production recommendation is changed by this module.
"""
import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.efficiency import partition_cover
from src.fetcher import load_from_csv
from src.number_predictor import NumberPredictor, POLICY
from src.prizes import fixed_table
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.scoring import rank_numbers, seeded_rng
from src.research.statistics import adjust_pvalues, inference

SIZES = (20, 30, 40)
MODELS = tuple(POLICY['candidates'])
TICKET_METRICS = ('any_prize', 'at_least5', 'at_least6', 'fixed_prize')
PROTOCOL = {'version': 1, 'mode': 'retrospective_exploratory', 'sizes': list(SIZES),
    'primary_metric': 'top20_hits', 'minimum_effect_numbers': .2,
    'ticket_budget': {'pick_n': 10, 'bets': 4, 'cost': 8, 'distinct_numbers': 40},
    'chronological_final_fraction': .2, 'minimum_effect_unit': 'numbers_per_issue',
    'selection': 'All three candidates fixed before execution; no hyperparameter or seed search.',
    'family': 'All full-period and final-segment comparisons jointly Holm corrected.',
    'default_replacement_allowed': False,
    'future_preregistered_confirmation_required': True}


def candidate_forecasts(records, config):
    model = NumberPredictor(config.seed)
    cursor = 0
    for forecast in rolling_forecasts(records, config):
        while cursor < forecast['history_count']:
            r = records[cursor]
            model.observe(r.issue, r.numbers)
            cursor += 1
        candidate = model.predict(forecast['issue'], refit=forecast['weight_refit'])
        assert candidate['data_cutoff'] == forecast['data_cutoff'] < candidate['issue']
        assert not candidate['training_cutoff'] or candidate['training_cutoff'] < candidate['issue']
        yield forecast, candidate


def number_candidates_next(records, issue, config):
    from src.research.engine import validate_history
    validate_history(records)
    if len(records) < config.warmup:
        raise ValueError('历史数据不足warmup')
    if not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit() or issue <= records[-1].issue:
        raise ValueError('预测期须晚于全部已观察标签')
    model = NumberPredictor(config.seed)
    for i, record in enumerate(records):
        model.observe(record.issue, record.numbers)
        n = i+1
        if n < len(records) and n >= config.warmup and (n-config.warmup) % config.refit_interval == 0:
            model.predict(records[n].issue, refit=True)
    return model.predict(issue, refit=(len(records)-config.warmup) % config.refit_interval == 0)


def _ticket_observations(hit_counts, issue):
    hits = np.asarray(hit_counts)
    fixed = np.zeros(11)
    for h, prize in fixed_table(issue)[10].items():
        fixed[h] = prize
    prizes = fixed[hits].sum(axis=-1)
    won = ((fixed[hits] > 0) | (hits == 10)).any(axis=-1)
    return {'any_prize': won.astype(float), 'at_least5': (hits.max(axis=-1) >= 5).astype(float),
        'at_least6': (hits.max(axis=-1) >= 6).astype(float), 'fixed_prize': prizes,
        'max_hits': hits.max(axis=-1).astype(float),
        'zero_hit_prize_only': (won & ~(((hits >= 5) & (fixed[hits] > 0)) | (hits == 10)).any(axis=-1)).astype(float)}


def _observation(ranking, draw, issue, probabilities=None):
    y = np.zeros(80)
    y[np.asarray(sorted(draw))-1] = 1
    tickets = partition_cover(ranking[:40])
    hits = y[np.asarray(tickets)-1].sum(axis=1).astype(int)
    ticket = _ticket_observations(hits[None, :], issue)
    result = {f'top{k}_hits': len(set(ranking[:k]) & draw) for k in SIZES}
    result.update({key: float(value[0]) for key, value in ticket.items()})
    result['fixed_net'] = result['fixed_prize']-8
    if probabilities is not None:
        p = np.asarray(probabilities)
        result['brier'] = float(np.mean((p-y)**2))
        result['log_loss'] = float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
    return result, tickets


def _matched_uniform(draw, issue, config):
    rng = seeded_rng(config.seed, issue, 'number_accuracy_v1_matched')
    permutations = np.asarray([rng.permutation(80) for _ in range(config.random_repeats)])
    y = np.zeros(80, dtype=int)
    y[np.asarray(sorted(draw))-1] = 1
    canonical = np.asarray(partition_cover(list(range(1, 41))))-1
    hits = y[permutations[:, canonical]].sum(axis=-1)
    result = _ticket_observations(hits, issue)
    return ({key: float(value.mean()) for key, value in result.items()},
            {key: float(value.std(ddof=1)/len(value)**.5) for key, value in result.items()})


def comparison_keys():
    keys = [f'{model}/top{k}_minus_{reference}' for model in MODELS for k in SIZES
            for reference in ('fusion', 'uniform_expectation', 'uniform_realization')]
    keys += [f'fusion/top{k}_minus_{ref}' for k in SIZES for ref in ('uniform_expectation', 'uniform_realization')]
    keys += [(f'{m}/minus_{ref}/fixed_prize' if metric == 'fixed_prize' else f'{m}/{metric}_minus_{ref}')
             for m in MODELS for metric in TICKET_METRICS for ref in ('fusion', 'matched_uniform')]
    keys += [f'{m}/{metric}_gain_over_uniform' for m in MODELS for metric in ('brier', 'log_loss')]
    return keys


def _differences(observed, matched):
    values = []
    for model in MODELS:
        for k in SIZES:
            hit = observed[model][f'top{k}_hits']
            values += [hit-observed['fusion'][f'top{k}_hits'], hit-k/4,
                       hit-observed['uniform'][f'top{k}_hits']]
    for k in SIZES:
        hit = observed['fusion'][f'top{k}_hits']
        values += [hit-k/4, hit-observed['uniform'][f'top{k}_hits']]
    for model in MODELS:
        for metric in TICKET_METRICS:
            values += [observed[model][metric]-observed['fusion'][metric],
                       observed[model][metric]-matched[metric]]
    for model in MODELS:
        for metric in ('brier', 'log_loss'):
            v = observed['uniform'][metric]-observed[model][metric]
            values.append(0. if abs(v) < 1e-15 else v)
    return values


def _summary(rows):
    result = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    return {'periods': len(rows), **result,
        'precision': {str(k): result[f'top{k}_hits']/k for k in SIZES},
        'draw_recall': {str(k): result[f'top{k}_hits']/20 for k in SIZES},
        'total_fixed_prize': sum(r['fixed_prize'] for r in rows), 'total_cost': 8*len(rows),
        'total_fixed_net': sum(r['fixed_net'] for r in rows)}


def evaluate(records, config, trace_path=None, progress=None):
    issues, differences, mc_errors = [], [], []
    series = {name: [] for name in (*MODELS, 'fusion', 'uniform')}
    by_issue = {r.issue:r for r in records}
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    latest_candidate = None
    try:
        for forecast, candidate in candidate_forecasts(records, config):
            issue = forecast['issue']
            uniform = rank_numbers(np.zeros(80), config.seed, issue, POLICY['tie_tag'])
            rankings = {'fusion': forecast['variants']['fusion_adaptive']['fusion_ranking'],
                        'uniform': uniform, **{n:r['ranking'] for n,r in candidate['models'].items()}}
            # Predictions above use history only. Current labels enter scoring below.
            draw = by_issue[issue].numbers
            observed, tickets = {}, {}
            for name, ranking in rankings.items():
                probabilities = candidate['models'][name]['probabilities'] if name in MODELS else np.full(80,.25) if name == 'uniform' else None
                observed[name], tickets[name] = _observation(ranking, draw, issue, probabilities)
                series[name].append(observed[name])
            matched, errors = _matched_uniform(draw, issue, config)
            differences.append(_differences(observed, matched))
            issues.append(issue)
            mc_errors.append(errors)
            latest_candidate = candidate
            if trace:
                trace.write(json.dumps({'issue':issue, 'data_cutoff':forecast['data_cutoff'],
                    'candidate':candidate, 'rankings':rankings, 'tickets':tickets,
                    'draw_numbers':sorted(draw), 'observations':observed,
                    'matched_uniform':matched, 'matched_uniform_mcse':errors}, separators=(',',':'))+'\n')
            if progress and len(issues)%200 == 0:
                progress(len(issues))
    finally:
        if trace:
            trace.close()
    if len(issues) < 2:
        raise ValueError('至少需要两期可评估的样本外开奖')
    keys = comparison_keys()
    stats_config = replace(config, pick_n=10, tickets=4, top_k=40, rescue_slots=0)
    full = inference(differences, keys, stats_config, issues=issues)
    split = max(1, min(len(issues)-1, int(len(issues)*.8)))
    hold = inference(differences[split:], keys, stats_config, issues=issues[split:])
    rows = [*full['comparisons'].values(), *hold['comparisons'].values()]
    for row, p in zip(rows, adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1. for r in rows])):
        row['p_holm_joint'] = p if row['p_raw'] is not None else None
    blocks = np.array_split(np.arange(len(issues)), min(config.stability_blocks,len(issues)))
    summaries = {name: {'mean': _summary(rows), 'final_segment': _summary(rows[split:]),
        'recent120': _summary(rows[-120:]), 'stability': [
            {'first_issue':issues[int(b[0])], 'last_issue':issues[int(b[-1])],
             **_summary([rows[int(i)] for i in b])} for b in blocks]} for name, rows in series.items()}
    gates = {}
    for model in MODELS:
        checks = [hold['comparisons'][f'{model}/top20_minus_{ref}'] for ref in ('fusion', 'uniform_expectation')]
        reasons = []
        if not all(r['effect'] >= PROTOCOL['minimum_effect_numbers'] and r['ci95'] and r['ci95'][0] > 0
                   and r['p_holm_joint'] is not None and r['p_holm_joint'] < .05 for r in checks):
            reasons.append('最终时间段Top20未同时通过对原融合、均匀期望的效应、区间和联合Holm门槛')
        for block, baseline in zip(summaries[model]['stability'], summaries['fusion']['stability']):
            if block['top20_hits'] <= max(5., baseline['top20_hits']):
                reasons.append('时间分块的Top20改善方向不一致')
                break
        if summaries[model]['final_segment']['brier'] > .1875+1e-15:
            reasons.append('最终时间段Brier评分劣于恒定25%边际基线')
        gates[model] = {'historical_pass': not reasons, 'default_replacement_allowed':False,
                        'reasons': reasons or ['历史门槛通过，仍需预登记未来确认']}
    return {'schema_version':1, 'protocol':dict(PROTOCOL), 'candidate_policy':dict(POLICY),
        'config':config.to_dict(), 'inference_config':stats_config.to_dict(),
        'source':source_snapshot(), 'history_sha256':history_digest(records),
        'periods':len(issues), 'first_issue':issues[0], 'last_issue':issues[-1],
        'development_periods':split, 'final_segment_first_issue':issues[split], 'final_segment_periods':len(issues)-split,
        'strategies':summaries, 'inference':full, 'final_segment_inference':hold,
        'joint_comparison_count':len(rows), 'gates':gates,
        'historically_qualified_models':[m for m,g in gates.items() if g['historical_pass']],
        'default_replacement_allowed':False, 'last_candidate_training':{k:v for k,v in latest_candidate.items() if k!='models'},
        'matched_uniform': {'repeats_per_issue':config.random_repeats,
            'method':'shared_uniform_number_label_permutations_of_four_disjoint_pick10_tickets',
            'mean_mcse':{key:float(np.mean([r[key] for r in mc_errors])) for key in mc_errors[0]}},
        'uniform_reference':{'top20_hits':5.,'top30_hits':7.5,'top40_hits':10.,'per_number_probability':.25,
            'brier':.1875,'log_loss':float(-.25*np.log(.25)-.75*np.log(.75))},
        'limitations':['完整历史已多次探索；末20%时间段不是未触碰的留出集，更不是未来确认。',
            '预测先于当前标签入训练；所有统计以开奖期为单位，不把80个号码当作80期独立样本。',
            '本轮联合校正不补偿此前已经进行的其它实验；不按历史最高均值更换默认推荐。',
            '所有构票均固定4注选十、8元、40个不同号码；本研究不是这些历史期实际发布的推荐。',
            '原融合只提供排名，未伪造为概率；Brier和对数损失仅检验新概率估计与恒定25%基线。',
            '至少一注中奖包括选十零命中返奖，另列至少5/6命中与仅零命中奖，不能混作选号准确度。',
            '固定奖按期号基础奖表结算，不含浮动奖、额外派奖和限赔；尾部事件不足时净收益只作描述。',
            '估计概率归一化到总和20仅为一致性约束，不能证明已经校准或存在预测优势。']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output/'trace-v1.jsonl.gz'
    report = evaluate(load_from_csv(args.history), ResearchConfig(), trace,
                      progress=lambda n: print(json.dumps({'processed':n}),flush=True))
    report['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope = write_new(args.output/'report-v1.json', report)
    print(json.dumps({'sha256':envelope['sha256'], 'periods':report['periods'],
        'qualified':report['historically_qualified_models'],
        'mean':{n:{k:v for k,v in r['mean'].items() if k in ('top20_hits','top30_hits','top40_hits','brier','any_prize','at_least5','at_least6','fixed_net')} for n,r in report['strategies'].items()}},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
