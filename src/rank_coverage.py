"""每种排序算法需要前多少名才能覆盖开奖号：严格滚动、先排序后看开奖。

排序信号不是校准后的中奖概率。均匀排序下，20个开奖号的第k个出现位置期望为
k*81/21，全包含20号的期望前缀约77.14；历史回放仍属探索性结果。
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from math import comb
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv, next_issue
from src.number_predictor import NumberPredictor, POLICY as NUMBER_POLICY
from src.cover_rank import CoverRanker
from src.rank_focus import RidgeRanker
from src.pairwise_rank import PairwiseRanker
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.scoring import EXPERTS, seeded_rng
from src.research.statistics import adjust_pvalues, block_bootstrap_means

CACHE_VERSION = 3
TARGETS = (10, 15, 18, 20)
THRESHOLDS = (30, 40, 50, 60, 70)
EXPERT_LABELS = dict(zip(EXPERTS, ('热号', '冷号', '遗漏', '跟随上期', '避开上期热号', '奇偶偏好', '分区轮动')))
RESEARCH = ([f'single:{e}' for e in EXPERTS] + ['fusion_equal', 'fusion_adaptive', 'weight_perturbed']
            + [f'without:{e}' for e in EXPERTS])
MODELS = tuple(NUMBER_POLICY['candidates'])
ALGORITHMS = (*RESEARCH, *MODELS, 'ridge_rank', 'pairwise_rank', 'cover_rank', 'uniform')
# 救援与构票权衡变体只改变候选池和票组，排序与这些算法相同。
SAME_RANKING = {'fusion_adaptive': ['rescue_all', 'rescue_random', 'tradeoff:0', 'tradeoff:1',
                                    *(f'rescue:{e}' for e in EXPERTS)]}


def label(name):
    if name.startswith('single:'):
        return '单专家·' + EXPERT_LABELS[name[7:]]
    if name.startswith('without:'):
        return '移除·' + EXPERT_LABELS[name[8:]]
    return {'fusion_equal': '等权融合', 'fusion_adaptive': '自适应融合（线上主排序）',
            'weight_perturbed': '扰动权重融合', 'marginal_eb': '长期频率收缩',
            'pooled_logistic': '多窗口逻辑回归', 'transition_ridge': '相邻期条件模型',
            'ridge_rank': '正则化岭回归排序', 'pairwise_rank': '成对学习排序（研究候选）',
            'cover_rank': '全覆盖最小池排序（研究候选）', 'uniform': '均匀随机对照'}[name]


def rankings(records, config, future_issue=None, *, audit=None, cover_audit=None, minimum_audit=None):
    """逐期产出 (期号, 数据截止期, {算法: 80号排序})；每期排序只用此前开奖。"""
    by_issue = {r.issue: r for r in records}
    predictor = NumberPredictor(config.seed)
    ridge = RidgeRanker(config)
    pairwise = PairwiseRanker(config)
    cover = CoverRanker(config)
    if minimum_audit is not None:
        from src.minimum_pool import MinimumPoolRanker
        minimum = MinimumPoolRanker(config, ALGORITHMS)
    cursor = 0
    for forecast in rolling_forecasts(records, config, future_issue=future_issue,
                                      emit_from=config.feature_window):
        issue = forecast['issue']
        scores = np.asarray([forecast['expert_scores'][e] for e in EXPERTS])
        if forecast['history_count'] >= config.warmup:
            while cursor < forecast['history_count']:
                predictor.observe(records[cursor].issue, records[cursor].numbers)
                cursor += 1
            models = predictor.predict(issue, refit=forecast['weight_refit'])['models']
            ranked = {name: forecast['variants'][name]['fusion_ranking'] for name in RESEARCH}
            ranked.update({name: models[name]['ranking'] for name in MODELS})
            ranked['ridge_rank'] = ridge.predict(issue, scores, forecast['data_cutoff'],
                                                 refit=forecast['weight_refit'])['ranking']
            candidate = pairwise.predict(issue, scores, forecast['data_cutoff'], refit=forecast['weight_refit'])
            ranked['pairwise_rank'] = candidate['ranking']
            if audit is not None:
                audit(candidate)
            covered = cover.predict(issue, scores, forecast['data_cutoff'], refit=forecast['weight_refit'])
            ranked['cover_rank'] = covered['ranking']
            if cover_audit is not None:
                cover_audit(covered)
            ranked['uniform'] = (seeded_rng(config.seed, issue, 'rank_coverage_uniform').permutation(80) + 1).tolist()
            if minimum_audit is not None:
                minimum_audit(minimum.predict(issue, ranked, scores, forecast['data_cutoff'],
                                             refit=forecast['weight_refit']))
            yield issue, forecast['data_cutoff'], ranked
            if minimum_audit is not None and issue in by_issue:
                minimum.observe(issue, ranked, scores, by_issue[issue].numbers)
        if issue in by_issue:
            ridge.observe(issue, scores, by_issue[issue].numbers)
            pairwise.observe(issue, scores, by_issue[issue].numbers)
            cover.observe(issue, scores, by_issue[issue].numbers)


def coverage(ranking, draw):
    """开奖号在排序中的名次，以及覆盖10/15/18/20个开奖号所需的最小前缀。"""
    position = {n: i + 1 for i, n in enumerate(ranking)}
    ranks = sorted(position[n] for n in draw)
    return ranks, {k: ranks[k - 1] for k in TARGETS}


def uniform_reference():
    total = comb(80, 20)
    def at_most(k, size):
        return sum(comb(size, j) * comb(80 - size, 20 - j) for j in range(k, 21)) / total
    return {'expected_prefix': {k: k * 81 / 21 for k in TARGETS},
            'probability_prefix_at_most': {k: {t: at_most(k, t) for t in THRESHOLDS} for k in TARGETS},
            'balls_for_all20_with_probability': {
                p: next(t for t in range(20, 81) if comb(t, 20) / total >= p) for p in (.05, .5, .8)}}


def summarize(rows, config, repeats=2000):
    reference = uniform_reference()
    issues = sorted({r['issue'] for r in rows})
    keys, columns = [], []
    for name in ALGORITHMS:
        values = {r['issue']: r for r in rows if r['algorithm'] == name}
        for k in TARGETS:
            keys.append((name, k))
            columns.append([values[i][f'need{k}'] - reference['expected_prefix'][k] for i in issues])
    data = np.asarray(columns).T
    boot = block_bootstrap_means(data, repeats, config.block_length, config.seed)
    means = data.mean(axis=0)
    centered = boot - means
    pvalues = ((np.abs(centered) >= np.abs(means)).sum(axis=0) + 1) / (repeats + 1)
    holm = adjust_pvalues(pvalues.tolist())
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    result = {}
    for j, (name, k) in enumerate(keys):
        need = np.asarray([r[f'need{k}'] for r in rows if r['algorithm'] == name])
        entry = result.setdefault(name, {'label': label(name), 'targets': {}})
        entry['targets'][k] = {
            'mean': float(need.mean()), 'median': float(np.median(need)),
            'p10': float(np.percentile(need, 10)), 'p90': float(np.percentile(need, 90)),
            'min': int(need.min()), 'max': int(need.max()),
            'share_at_most': {t: float((need <= t).mean()) for t in THRESHOLDS},
            'minus_uniform_expectation': float(means[j]), 'ci95': [float(low[j]), float(high[j])],
            'p_value': float(pvalues[j]), 'holm_p': float(holm[j])}
    return {'periods': len(issues), 'first_issue': issues[0], 'last_issue': issues[-1],
            'uniform_reference': reference, 'algorithms': result, 'same_ranking': SAME_RANKING,
            'inference': f'按开奖期做{config.block_length}期循环时间块bootstrap（{repeats}次），'
                         f'{len(keys)}项比较统一Holm校正；负值表示比均匀少用的球数。历史回放为探索性结果。'}


def evaluate(records, config, output):
    output.mkdir(parents=True, exist_ok=False)
    draws = {r.issue: r.numbers for r in records}
    upcoming = next_issue(records)
    rows, latest = [], None
    with (output / 'per_issue.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['issue', 'data_cutoff', 'algorithm', *(f'need{k}' for k in TARGETS), 'winning_ranks'])
        for issue, cutoff, ranked in rankings(records, config, future_issue=upcoming):
            if issue not in draws:
                latest = {'issue': issue, 'data_cutoff': cutoff, 'status': 'pending',
                          'rankings': {name: {'label': label(name), 'ranking': ranked[name]} for name in ALGORITHMS}}
                continue
            for name in ALGORITHMS:
                ranks, need = coverage(ranked[name], draws[issue])
                rows.append({'issue': issue, 'algorithm': name, **{f'need{k}': v for k, v in need.items()}})
                writer.writerow([issue, cutoff, name, *need.values(), ' '.join(map(str, ranks))])
            last = {'issue': issue, 'data_cutoff': cutoff, 'draw_numbers': sorted(draws[issue]),
                    'rankings': {name: {'label': label(name), 'ranking': ranked[name],
                                        'winning_ranks': coverage(ranked[name], draws[issue])[0]}
                                 for name in ALGORITHMS}}
    report = summarize(rows, config)
    report['config'] = config.to_dict()
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (output / 'latest_settled.json').write_text(json.dumps(last, ensure_ascii=False, indent=1), encoding='utf-8')
    if latest:
        (output / 'next_issue.json').write_text(json.dumps(latest, ensure_ascii=False, indent=1), encoding='utf-8')
    return report, last, latest


def live_config(data):
    """与每日冻结相同的研究配置，保证重算的融合排序可与冻结档案逐号核对。"""
    settings = data / 'recommendations.json'
    research = json.loads(settings.read_text()).get('research', {}) if settings.exists() else {}
    return ResearchConfig(**research)


def upcoming_issue(data, records):
    """优先使用已冻结的下一期期号；没有冻结时按开奖缓存推算。"""
    frozen = sorted(p.stem for p in (data / 'recommendations' / 'daily').glob('*.json')
                    if p.stem.isdigit() and p.stem > records[-1].issue)
    return frozen[0] if frozen else next_issue(records)


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    names = ('src/rank_coverage.py', 'src/minimum_pool.py', 'src/research/minimum_pool.py',
             'src/pairwise_rank.py', 'src/cover_rank.py', 'src/rank_focus.py',
             'src/number_predictor.py', 'src/research/engine.py', 'src/research/pipeline.py',
             'src/research/scoring.py', 'src/research/config.py', 'src/research/statistics.py',
             'src/native.py', 'liblottery_core.so')
    return hashlib.sha256(b''.join(name.encode()+b'\0'+
        ((root/name).read_bytes() if (root/name).is_file() else b'missing') for name in names)).hexdigest()


def cached(data):
    """按开奖历史、待开奖期与配置缓存全部期的排序；任一变化时重算并清除旧缓存。"""
    history = data / 'kl8_history.csv'
    config = live_config(data)
    raw = history.read_bytes()
    records = load_from_csv(history)
    upcoming = upcoming_issue(data, records)
    algorithm_source = source_fingerprint()
    key = hashlib.sha256(raw + json.dumps([CACHE_VERSION, algorithm_source, upcoming, config.to_dict()], sort_keys=True).encode()).hexdigest()[:24]
    root = data / 'rank_coverage'
    target = root / key
    if not (target / 'meta.json').exists():
        from src.research.minimum_pool import collect, compare, required_prefixes
        from src.minimum_pool import TARGETS as MINIMUM_TARGETS
        draws = {r.issue: r.numbers for r in records}
        collected = collect(records, config, future_issue=upcoming)
        issues, cutoffs = collected['issues'], collected['data_cutoffs']
        matrix, candidate = collected['original'], collected['candidate']
        rows = []
        for i, issue in enumerate(issues):
            if issue in draws:
                for j, name in enumerate(ALGORITHMS):
                    rows.append({'issue': issue, 'algorithm': name,
                                 **{f'need{k}': v for k, v in coverage(matrix[i, j].tolist(), draws[issue])[1].items()}})
        report = summarize(rows, config)
        minimum_report = compare(matrix, candidate, records, issues, list(ALGORITHMS), config)
        original_needs, indices = required_prefixes(matrix, records, issues)
        candidate_needs, _ = required_prefixes(candidate, records, issues)
        needs = np.zeros((len(issues), len(ALGORITHMS), 2, len(MINIMUM_TARGETS)), dtype=np.uint8)
        needs[indices, :, 0, :] = original_needs
        needs[indices, :, 1, :] = candidate_needs
        root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=root, prefix='.tmp-'))
        np.save(temporary / 'rankings.npy', matrix)
        np.save(temporary / 'minimum-rankings.npy', candidate)
        np.save(temporary / 'minimum-needs.npy', needs)
        (temporary / 'meta.json').write_text(json.dumps({
            'version': CACHE_VERSION, 'cache_key': key, 'algorithm_source_sha256': algorithm_source,
            'history_sha256': hashlib.sha256(raw).hexdigest(), 'config': config.to_dict(),
            'issues': issues, 'data_cutoffs': cutoffs, 'algorithms': list(ALGORITHMS), 'report': report,
            'minimum_pool': minimum_report, 'minimum_training': collected['training_audit']},
            ensure_ascii=False), encoding='utf-8')
        try:
            os.rename(temporary, target)
        except OSError:
            shutil.rmtree(temporary, ignore_errors=True)
        for old in root.iterdir():
            if old.is_dir() and old.name != key:
                shutil.rmtree(old, ignore_errors=True)
    meta = json.loads((target / 'meta.json').read_text(encoding='utf-8'))
    return meta, np.load(target / 'rankings.npy')


def overview(data):
    meta, _ = cached(data)
    settled = {r.issue for r in load_from_csv(data / 'kl8_history.csv')}
    return {'issues': [{'issue': i, 'settled': i in settled} for i in reversed(meta['issues'])],
            'algorithms': [{'name': n, 'label': label(n)} for n in meta['algorithms']],
            'report': meta['report'], 'history_sha256': meta['history_sha256'],
            'minimum_pool': meta['minimum_pool']}


def issue_view(data, issue, *, minimum_target=5, minimum_coverage=.5, pool_limit=20, include_observational=True):
    from src.minimum_pool import TARGETS as MINIMUM_TARGETS, calibrated_size, uniform_size
    uniform_size(minimum_target, minimum_coverage)
    meta, matrix = cached(data)
    if issue not in meta['issues']:
        raise KeyError('该期没有可用的滚动排序')
    index = meta['issues'].index(issue)
    cache = data / 'rank_coverage' / meta['cache_key']
    candidates = np.load(cache / 'minimum-rankings.npy', mmap_mode='r')
    needs = np.load(cache / 'minimum-needs.npy', mmap_mode='r')
    column = MINIMUM_TARGETS.index(minimum_target)
    draw = next((r.numbers for r in load_from_csv(data / 'kl8_history.csv') if r.issue == issue), None)
    algorithms = []
    for j, name in enumerate(meta['algorithms']):
        ranking = matrix[index, j].tolist()
        item = {'name': name, 'label': label(name), 'ranking': ranking}
        if draw is not None:
            item['winning_ranks'], item['need'] = coverage(ranking, draw)
        candidate = candidates[index, j].tolist()
        pools = {}
        for variant, order, slot in (('original', ranking, 0), ('candidate', candidate, 1)):
            prior = [int(n) for n in needs[:index, j, slot, column] if n > 0]
            calibrated = calibrated_size(prior, minimum_target, minimum_coverage, limit=pool_limit)
            size = calibrated['size']
            numbers = order[:size]
            hits = None if draw is None else len(set(numbers) & draw)
            pools[variant] = {**calibrated, 'numbers': numbers,
                'calibration_cutoff': meta['issues'][index-1] if prior else None,
                'hits': hits, 'covers_target': None if hits is None else hits >= minimum_target}
        item['minimum_pool'] = {**pools, 'candidate_ranking': candidate,
            'candidate_need': None if draw is None else coverage(candidate, draw)[1],
            'training': meta['minimum_training'][index],
            'gate': meta['minimum_pool']['algorithms'][name]['gate'],
            'is_frozen': False, 'basis': 'causal_historical_reconstruction'}
        algorithms.append(item)
    frozen = {'available': False}
    archive = data / 'recommendations' / 'daily' / f'{issue}.json'
    if archive.exists():
        from src.research.audit import read_checked
        payload = read_checked(archive)['payload']
        ranking = payload['forecast']['variants']['fusion_adaptive']['fusion_ranking']
        frozen = {'available': True, 'matches_recomputed': ranking == algorithms[ALGORITHMS.index('fusion_adaptive')]['ranking']}
    observational = {}
    if include_observational:
        from src.full_history_rank import observational_ranking
        observational['observational'] = observational_ranking(data, issue)
    return {'issue': issue, 'data_cutoff': meta['data_cutoffs'][index], 'status': 'settled' if draw else 'pending',
            'draw_numbers': sorted(draw) if draw else None, 'algorithms': algorithms, 'frozen_fusion': frozen,
            'minimum_pool_settings': {'target': minimum_target, 'reference_coverage': minimum_coverage,
                                      'pool_limit': pool_limit},
            **observational,
            'same_ranking': SAME_RANKING, 'uniform_reference': meta['report']['uniform_reference']}


def print_report(report, last, latest):
    ref = report['uniform_reference']
    print(f"严格滚动 {report['periods']} 期（{report['first_issue']}～{report['last_issue']}），每期排序只用此前开奖。")
    print('覆盖k个开奖号所需最小前缀（越小越好）；括号内为与均匀期望之差及Holm校正p值。')
    print(f"{'算法':<16}" + ''.join(f'{"覆盖"+str(k)+"个":>18}' for k in TARGETS) + f"{'全中20≤60球占比':>16}")
    expected = ''.join(f"{ref['expected_prefix'][k]:>18.2f}" for k in TARGETS)
    print(f"{'均匀理论期望':<16}{expected}{ref['probability_prefix_at_most'][20][60]:>16.3%}")
    for name, entry in report['algorithms'].items():
        cells = ''.join(f"{t['mean']:>7.2f}({t['minus_uniform_expectation']:+.2f},p={t['holm_p']:.2f})"
                        for t in entry['targets'].values())
        print(f"{entry['label']:<16}{cells}{entry['targets'][20]['share_at_most'][60]:>16.2%}")
    print(f"均匀排序下，全包含20个开奖号有50%把握需前{ref['balls_for_all20_with_probability'][.5]}个球，"
          f"80%把握需前{ref['balls_for_all20_with_probability'][.8]}个球。")
    print(f"\n最近已开奖 {last['issue']}：各算法覆盖全部20个开奖号所需球数")
    for name, item in last['rankings'].items():
        print(f"  {item['label']:<16} 前{item['winning_ranks'][-1]:>2}名  开奖号名次 {item['winning_ranks']}")
    if latest:
        print(f"\n待开奖 {latest['issue']}（数据截止 {latest['data_cutoff']}）各算法前20名：")
        for name, item in latest['rankings'].items():
            print(f"  {item['label']:<16} {' '.join(f'{n:02d}' for n in item['ranking'][:20])}")


def main():
    parser = argparse.ArgumentParser(description='各排序算法覆盖开奖号所需球数（严格滚动）')
    parser.add_argument('--history', type=Path, default=Path('data/kl8_history.csv'))
    parser.add_argument('--output', type=Path, required=True, help='新的输出目录，不能已存在')
    args = parser.parse_args()
    print_report(*evaluate(load_from_csv(args.history), ResearchConfig(), args.output))


if __name__ == '__main__':
    main()
