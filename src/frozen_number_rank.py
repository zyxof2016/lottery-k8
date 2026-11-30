"""A causal re-ranking of the bands around the daily pool cutoffs."""

from collections import deque

import numpy as np

from src.research.engine import rolling_forecasts
from src.research.scoring import EXPERTS

SIZES = (10, 11, 20, 40)
# One-based inclusive bounds. Each band retains its original members.
BANDS = ((6, 15), (16, 25), (36, 45))
POLICY = {
    'version': 1,
    'method': 'cutoff_band_ridge',
    'bands': [list(band) for band in BANDS],
    'sizes': list(SIZES),
    'ridge_penalty_per_row': .25,
    'original_rank_step': .01,
    'minimum_training_periods': 30,
}


def original_ranking(forecast):
    return forecast['variants']['fusion_adaptive']['fusion_ranking']


def _band_features(forecast, numbers):
    scores = np.asarray([forecast['expert_scores'][name] for name in EXPERTS])
    features = scores[:, np.asarray(numbers) - 1].T
    return features - features.mean(axis=0)


def _reorder(forecast, coefficients):
    ranking = list(original_ranking(forecast))
    for (first, last), beta in zip(BANDS, coefficients, strict=True):
        band = ranking[first - 1:last]
        signals = _band_features(forecast, band) @ beta
        signals -= np.arange(len(band)) * POLICY['original_rank_step']
        order = sorted(range(len(band)), key=lambda i: -signals[i])
        ranking[first - 1:last] = [band[i] for i in order]
    return ranking


class CutoffBandRanker:
    def __init__(self, window):
        self.training = deque(maxlen=window)

    def observe(self, forecast, record):
        if (forecast['issue'] != record.issue or forecast['data_cutoff'] >= record.issue
                or (self.training and record.issue <= self.training[-1][0])):
            raise ValueError('门槛排序训练期号或输入截止不一致')
        ranking = original_ranking(forecast)
        grams, targets = [], []
        for first, last in BANDS:
            numbers = ranking[first - 1:last]
            features = _band_features(forecast, numbers)
            hits = np.asarray([n in record.numbers for n in numbers], dtype=float)
            grams.append(features.T @ features)
            targets.append(features.T @ (hits - hits.mean()))
        self.training.append((record.issue, np.asarray(grams), np.asarray(targets)))

    def rank(self, forecast):
        count = len(self.training)
        cutoff = self.training[-1][0] if count else None
        if cutoff and not cutoff <= forecast['data_cutoff'] < forecast['issue']:
            raise ValueError('门槛排序使用了未来训练标签')
        coefficients = None
        if count >= POLICY['minimum_training_periods']:
            grams = np.sum([entry[1] for entry in self.training], axis=0)
            targets = np.sum([entry[2] for entry in self.training], axis=0)
            beta = []
            for i, (first, last) in enumerate(BANDS):
                penalty = POLICY['ridge_penalty_per_row'] * count * (last - first + 1)
                beta.append(np.linalg.solve(grams[i] + penalty * np.eye(len(EXPERTS)), targets[i]))
            coefficients = np.asarray(beta).tolist()
        return {
            'policy': POLICY,
            'issue': forecast['issue'],
            'data_cutoff': forecast['data_cutoff'],
            'training_cutoff': cutoff,
            'training_first_issue': self.training[0][0] if count else None,
            'training_periods': count,
            'coefficients': coefficients,
            'ranking': _reorder(forecast, coefficients) if coefficients is not None else list(original_ranking(forecast)),
        }


def freeze_comparison(records, forecast, config):
    """Train on prior issued-rule forecasts with the same model configuration."""
    if (not records or records[-1].issue != forecast['data_cutoff']
            or forecast['history_count'] != len(records) or forecast['data_cutoff'] >= forecast['issue']):
        raise ValueError('冻结排序与开奖输入前缀不一致')
    ranker = CutoffBandRanker(config.weight_window)
    start = max(config.warmup, len(records) - config.weight_window)
    if start < len(records):
        forecasts = rolling_forecasts(records, config, emit_from=start)
        for previous, record in zip(forecasts, records[start:], strict=True):
            ranker.observe(previous, record)
    return ranker.rank(forecast)


def comparison_view(payload, draw_numbers):
    """Read the recorded ranking and add outcomes without changing its order."""
    saved = payload.get('frozen_number_comparison') if payload.get('kind') == 'daily' else None
    if saved is None:
        return None
    forecast = payload['forecast']
    baseline = original_ranking(forecast)
    ranking = saved['ranking']
    cutoff = saved['training_cutoff']
    count = saved['training_periods']
    coefficients = saved['coefficients']
    if (saved['policy'] != POLICY or saved['issue'] != payload['issue']
            or saved['data_cutoff'] != payload['data_cutoff'] or saved['data_cutoff'] >= saved['issue']
            or type(count) is not int or count < 0
            or (count and (not isinstance(cutoff, str) or not isinstance(saved['training_first_issue'], str)
                           or not saved['training_first_issue'] <= cutoff <= saved['data_cutoff']))
            or (not count and (cutoff is not None or saved['training_first_issue'] is not None))
            or (coefficients is not None) != (count >= POLICY['minimum_training_periods'])
            or len(ranking) != 80 or set(ranking) != set(range(1, 81))):
        raise ValueError('冻结号码排序对照的期号、窗口或排名不一致')
    if coefficients is not None:
        beta = np.asarray(coefficients, dtype=float)
        if beta.shape != (len(BANDS), len(EXPERTS)) or not np.isfinite(beta).all():
            raise ValueError('冻结排序训练系数无效')
    movable = {i for first, last in BANDS for i in range(first - 1, last)}
    if (any(ranking[i] != baseline[i] for i in range(80) if i not in movable)
            or any(set(ranking[a - 1:b]) != set(baseline[a - 1:b]) for a, b in BANDS)
            or (coefficients is None and ranking != baseline)):
        raise ValueError('冻结候选改动超出原排名门槛范围')
    draw = None if draw_numbers is None else set(draw_numbers)
    pools = []
    for size in SIZES:
        original = baseline[:size]
        candidate = ranking[:size]
        added = [n for n in candidate if n not in original]
        removed = [n for n in original if n not in candidate]
        original_hits = None if draw is None else len(draw.intersection(original))
        candidate_hits = None if draw is None else len(draw.intersection(candidate))
        pools.append({'size': size, 'original': original, 'candidate': candidate,
                      'added': added, 'removed': removed, 'original_hits': original_hits,
                      'candidate_hits': candidate_hits,
                      'hit_delta': None if draw is None else candidate_hits - original_hits})
    return {**saved, 'baseline_ranking': baseline, 'pools': pools,
            'status': 'pending' if draw is None else 'settled', 'fitted': coefficients is not None,
            'default_replacement_allowed': False}
