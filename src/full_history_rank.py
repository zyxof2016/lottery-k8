"""Observational cover ranking fit on every settled draw.

The published cover ranker keeps the configured training window and learns a
draw only after that issue's ranking was produced. This fit keeps every settled
draw available at cache time, then applies the one coefficient vector to each
issue's pre-draw expert scores. A settled issue is inside the training set.
The pending issue has no draw in the fit. Neither result replaces the published
ranking or a frozen ticket.
"""
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.cover_rank import POLICY, CoverRanker, cover_loss
from src.research.engine import rolling_forecasts
from src.research.scoring import EXPERTS, rank_numbers
from scipy.optimize import minimize

NAME = 'full_history_cover'
LABEL = '全历史拟合·全覆盖（仅观察）'
NOTE = ('用截至最新开奖的全部已开奖期，按全覆盖损失拟合一次。查看已开奖期时，该期开奖已进入拟合，名次是样本内观察，不是当时的开奖前排序。待开奖期没有把尚未开出的号码放进拟合。不替换主排序，也不改冻结号码池。')
TAG = 'full_history_cover_v1'


def _fit(records, config, future_issue):
    collected = []
    for forecast in rolling_forecasts(records, config, future_issue=future_issue,
                                      emit_from=config.feature_window):
        if forecast['history_count'] < config.warmup:
            continue
        scores = np.asarray([forecast['expert_scores'][name] for name in EXPERTS], float)
        draw = next((record.numbers for record in records if record.issue == forecast['issue']), None)
        collected.append((forecast['issue'], forecast['data_cutoff'], scores, draw))
    if not collected:
        raise ValueError('没有可拟合的历史期')
    ranker = CoverRanker(replace(config, weight_window=len(collected) + 1))
    for issue, _cutoff, scores, draw in collected:
        if draw is not None:
            ranker.observe(issue, scores, draw)
    periods = len(ranker.history)
    coefficients = np.zeros(len(EXPERTS))
    fallback = periods < POLICY['minimum_training_periods']
    reason = 'insufficient_history' if fallback else None
    iterations = 0
    if not fallback:
        positive, negative = ranker._batches()
        result = minimize(cover_loss, coefficients, args=(positive, negative), jac=True,
                          method='L-BFGS-B', options={'maxiter': POLICY['maximum_iterations'], 'gtol': 1e-7, 'ftol': 1e-12})
        iterations = int(result.nit)
        if bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun)):
            coefficients = result.x.copy()
        else:
            fallback = True
            reason = 'optimizer_not_converged'
    rankings = {}
    for issue, _cutoff, scores, _draw in collected:
        signals = coefficients @ (scores - .5)
        rankings[issue] = rank_numbers(signals, config.seed, issue, TAG)
    trained = [item for item in collected if item[3] is not None]
    return {'available': True, 'name': NAME, 'label': LABEL, 'note': NOTE, 'observational': True,
            'training_periods': periods,
            'training_first_issue': trained[0][0] if trained else None,
            'training_cutoff': trained[-1][0] if trained else None,
            'fallback': fallback, 'fallback_reason': reason, 'iterations': iterations,
            'rankings': rankings}


def _cache_key(raw, config, future_issue):
    root = Path(__file__).resolve().parents[1]
    blobs = []
    for name in ('src/full_history_rank.py', 'src/cover_rank.py'):
        blobs.append(name.encode() + b'\0' + (root / name).read_bytes())
    identity = hashlib.sha256(b''.join(blobs)).hexdigest()
    return hashlib.sha256(raw + json.dumps([1, identity, future_issue, config.to_dict()], sort_keys=True).encode()).hexdigest()[:24]


def load(data):
    from src.fetcher import load_from_csv
    from src.rank_coverage import live_config, upcoming_issue
    history = data / 'kl8_history.csv'
    raw = history.read_bytes()
    records = load_from_csv(history)
    config = live_config(data)
    future = upcoming_issue(data, records)
    key = _cache_key(raw, config, future)
    root = data / 'full_history_rank'
    target = root / key / 'ranking.json'
    if not target.is_file():
        payload = _fit(records, config, future)
        root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=root, prefix='.tmp-'))
        (temporary / 'ranking.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        destination = root / key
        try:
            os.rename(temporary, destination)
        except OSError:
            shutil.rmtree(temporary, ignore_errors=True)
            if not target.is_file():
                raise
        for old in root.iterdir():
            if old.is_dir() and old.name != key:
                shutil.rmtree(old, ignore_errors=True)
    return json.loads(target.read_text(encoding='utf-8'))


def observational_ranking(data, issue):
    """One issue's order from the all-history fit. Missing issues stay unavailable."""
    from src.rank_coverage import coverage
    from src.fetcher import load_from_csv
    bundle = load(data)
    ranking = bundle['rankings'].get(issue)
    if ranking is None:
        return {'available': False, 'name': NAME, 'label': LABEL, 'note': NOTE,
                'reason': '该期没有全历史拟合排序'}
    draw = next((record.numbers for record in load_from_csv(data / 'kl8_history.csv') if record.issue == issue), None)
    item = {'available': True, 'name': NAME, 'label': LABEL, 'note': NOTE, 'observational': True,
            'ranking': ranking, 'training_periods': bundle['training_periods'],
            'training_first_issue': bundle['training_first_issue'],
            'training_cutoff': bundle['training_cutoff'],
            'fallback': bundle['fallback'], 'fallback_reason': bundle['fallback_reason'],
            'includes_viewed_draw': draw is not None}
    if draw is not None:
        item['winning_ranks'], item['need'] = coverage(ranking, draw)
    return item
