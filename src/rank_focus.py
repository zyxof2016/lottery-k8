"""Causal regularized ranking experiment and factual rank diagnostics.

Signed ridge coefficients replace a positive-weight simplex in the candidate.
They handle collinear, opposing heuristic scores without treating each as an
independent vote. Ranking signals are not calibrated winning probabilities.
"""
from collections import deque
from math import comb

import numpy as np

from src.research.scoring import EXPERTS, rank_numbers

POLICY = {'version': 1, 'name': 'ridge_rank_v1', 'regularization_per_number': .05,
          'minimum_training_periods': 30, 'feature_center': .5, 'label_center': .25,
          'score_kind': 'regularized_rank_signal_not_probability',
          'primary_metric': 'top20_hits', 'minimum_effect': .2,
          'promotion_rule': '候选减原融合及候选减均匀的Top20差均须Holm p<0.05、95%CI下限>0、效应>=0.2，并在各时间块方向一致；历史探索仍不能替代未来确认。'}


def _scores(scores):
    result = np.asarray(scores, dtype=float)
    if result.shape != (7, 80) or not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError('排序实验需要有效的7×80历史专家评分')
    return result


def _draw(numbers):
    values = list(numbers)
    if len(values) != 20 or len(set(values)) != 20 or any(type(n) is not int or not 1 <= n <= 80 for n in values):
        raise ValueError('需要20个不同的有效开奖号')
    return set(values)


class RidgeRanker:
    def __init__(self, config):
        self.config = config
        self.history = deque(maxlen=config.weight_window)
        self.coefficients = np.zeros(7)
        self.fitted = None

    def observe(self, issue, scores, draw_numbers):
        if self.history and issue <= self.history[-1][0]:
            raise ValueError('训练标签期号必须严格递增')
        x = _scores(scores).T - POLICY['feature_center']
        y = np.full(80, -POLICY['label_center'])
        for n in _draw(draw_numbers): y[n-1] += 1
        # Sufficient statistics only: O(window*7^2) rather than 80*window rows.
        self.history.append((issue, x.T @ x, x.T @ y))

    def predict(self, issue, scores, data_cutoff, *, refit=False):
        if data_cutoff >= issue or (self.history and self.history[-1][0] > data_cutoff):
            raise ValueError('排序预测存在前视数据')
        scores = _scores(scores)
        if refit or self.fitted is None:
            periods = len(self.history)
            if periods >= POLICY['minimum_training_periods']:
                gram = sum((entry[1] for entry in self.history), np.zeros((7, 7)))
                target = sum((entry[2] for entry in self.history), np.zeros(7))
                penalty = POLICY['regularization_per_number'] * 80 * periods
                self.coefficients = np.linalg.solve(gram + penalty*np.eye(7), target)
            else:
                self.coefficients = np.zeros(7)
            self.fitted = {'training_periods': periods,
                'training_first_issue': self.history[0][0] if periods else None,
                'training_cutoff': self.history[-1][0] if periods else None,
                'refit_issue': issue, 'fallback': periods < POLICY['minimum_training_periods']}
        signals = self.coefficients @ (scores - POLICY['feature_center'])
        return {'issue': issue, 'data_cutoff': data_cutoff, **self.fitted,
            'ranking': rank_numbers(signals, self.config.seed, issue, POLICY['name']),
            'scores': signals.tolist(), 'coefficients': dict(zip(EXPERTS, self.coefficients.tolist())),
            'policy': dict(POLICY), 'score_kind': POLICY['score_kind']}


def rank_diagnostics(ranking, draw_numbers=None):
    if len(ranking) != 80 or set(ranking) != set(range(1, 81)) or any(type(n) is not int for n in ranking):
        raise ValueError('需要完整有效的80球冻结排名')
    draw = None if draw_numbers is None else _draw(draw_numbers)
    positions = None if draw is None else sorted(ranking.index(n)+1 for n in draw)
    return {'available': True, 'basis': 'frozen_ranking_readonly', 'status': 'pending' if draw is None else 'settled',
        'winning_ranks': positions, 'mean_winning_rank': None if draw is None else float(np.mean(positions)),
        'minimum_prefix_for_all': None if draw is None else max(positions),
        'rank_span': None if draw is None else max(positions)-min(positions),
        'top_k': [{'k': k, 'hits': None if draw is None else sum(r <= k for r in positions),
                   'hit_numbers': None if draw is None else sorted(set(ranking[:k]) & draw),
                   'uniform_expected_hits': k/4} for k in (10, 20, 30, 40)],
        'uniform_reference': {'mean_winning_rank': 40.5, 'expected_max_winning_rank': 20*81/21,
            'expected_rank_span': 19*81/21,
            'top20_all_winners_probability': 1/comb(80, 20)},
        'note': '排名分散本身不证明程序错误；须与同大小均匀池逐期比较。开奖后最小前缀仅为诊断，不能回填推荐池。'}


def rolling_rank_forecasts(records, config):
    from src.research.engine import rolling_forecasts
    model = RidgeRanker(config)
    by_issue = {r.issue: r for r in records}
    for forecast in rolling_forecasts(records, config, emit_from=config.feature_window):
        scores = np.asarray([forecast['expert_scores'][e] for e in EXPERTS])
        if forecast['history_count'] >= config.warmup:
            candidate = model.predict(forecast['issue'], scores, forecast['data_cutoff'], refit=forecast['weight_refit'])
            yield forecast, candidate
        # Delivery precedes learning from this period's labels.
        model.observe(forecast['issue'], scores, by_issue[forecast['issue']].numbers)
