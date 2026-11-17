"""Causal budget-aware ranking corrections and prior-only minimum pool sizing."""
from collections import deque
from functools import lru_cache
from math import ceil, comb
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.rank_focus import _draw, _scores
from src.research.scoring import EXPERTS, rank_numbers

TARGETS = (5, 10, 15, 18, 20)
POLICY = {'version': 2, 'name': 'minimum_pool_v2',
          'objective': 'soft_fixed_budget_hit_density',
          'primary_metric': 'top20_hits', 'minimum_hit_gain': .2,
          'training_budgets': (10, 20, 30), 'budget_temperature': .1,
          'l2_penalty': .05, 'parent_rank_prior': 1.,
          'minimum_training_periods': 30, 'maximum_iterations': 60,
          'calibration_window': 120, 'minimum_calibration_periods': 30,
          'default_target': 5, 'default_coverage': .5, 'default_pool_limit': 20,
          'seed_search': False, 'parameter_search': False,
          'default_replacement_allowed': False, 'future_confirmation_required': True}


def soft_pool(scores, budget):
    """Smoothly select exactly budget positions; its threshold is implicit."""
    temperature = POLICY['budget_temperature']
    centered = scores-scores.mean(axis=-1, keepdims=True)
    lower = centered.min(axis=-1)-40*temperature
    upper = centered.max(axis=-1)+40*temperature
    threshold = np.full(centered.shape[:-1], temperature*np.log((80-budget)/budget))
    for _ in range(40):
        selected = expit((centered-threshold[..., None])/temperature)
        error = selected.sum(axis=-1)-budget
        if np.max(np.abs(error)) < 1e-9:
            break
        derivative = (selected*(1-selected)).sum(axis=-1)/temperature
        lower = np.where(error > 0, threshold, lower)
        upper = np.where(error < 0, threshold, upper)
        proposed = threshold+error/np.maximum(derivative, 1e-12)
        threshold = np.where((proposed > lower) & (proposed < upper), proposed, (lower+upper)/2)
    return expit((centered-threshold[..., None])/temperature)


def budget_loss(beta, positive, negative, penalty=POLICY['l2_penalty']):
    """Maximize positive density at fixed 10/20/30-number budgets, without expansion."""
    periods, algorithms, _, features = positive.shape
    coefficients = np.asarray(beta).reshape(algorithms, features)
    x = np.concatenate((positive, negative), axis=2)
    scores = np.einsum('tawd,ad->taw', x, coefficients)
    value, gradient = 0., np.zeros_like(coefficients)
    for budget in POLICY['training_budgets']:
        selected = soft_pool(scores, budget)
        derivative = selected*(1-selected)/POLICY['budget_temperature']
        positive_share = derivative[:, :, :20].sum(axis=-1)/np.maximum(derivative.sum(axis=-1), 1e-12)
        score_gradient = derivative*(-positive_share[:, :, None])
        score_gradient[:, :, :20] += derivative[:, :, :20]
        value -= selected[:, :, :20].sum(axis=-1).mean()/budget
        gradient -= np.einsum('taw,tawd->ad', score_gradient, x)/(budget*periods*algorithms)
    value /= len(POLICY['training_budgets'])
    gradient /= len(POLICY['training_budgets'])
    prior = np.zeros_like(coefficients); prior[:, 0] = POLICY['parent_rank_prior']
    value += penalty*np.square(coefficients-prior).sum()/(2*algorithms)
    gradient += penalty*(coefficients-prior)/algorithms
    return float(value), gradient.ravel()


def checked_ranks(orders, algorithms):
    if set(orders) != set(algorithms):
        raise ValueError('最小池修正须保留全部原算法')
    result = []
    for name in algorithms:
        ranking = list(orders[name])
        if (len(ranking) != 80 or set(ranking) != set(range(1, 81))
                or any(type(n) is not int for n in ranking)):
            raise ValueError('最小池修正需要原始完整80号排名')
        positions = np.empty(80)
        positions[np.asarray(ranking)-1] = np.linspace(1., 0., 80)
        result.append(positions)
    return np.asarray(result)


class MinimumPoolRanker:
    """One correction per algorithm; original rankings are immutable controls."""
    def __init__(self, config, algorithms):
        self.config = config
        self.algorithms = tuple(algorithms)
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError('最小池修正须指定不重复的算法名')
        self.history = deque(maxlen=config.weight_window)
        self.coefficients = np.zeros((len(self.algorithms), 1+len(EXPERTS)))
        self.coefficients[:, 0] = POLICY['parent_rank_prior']
        self.fitted = None

    def observe(self, issue, orders, scores, draw_numbers):
        if (not isinstance(issue, str) or not re.fullmatch(r'\d{7}', issue)
                or self.history and issue <= self.history[-1][0]):
            raise ValueError('最小池训练期号须严格递增')
        parents = checked_ranks(orders, self.algorithms)
        shared = _scores(scores).copy()
        draw = _draw(draw_numbers)
        mask = np.asarray([n in draw for n in range(1, 81)])
        self.history.append((issue, parents, shared, mask))

    def training_features(self):
        dimensions = (len(self.history), len(self.algorithms))
        positive = np.empty((*dimensions, 20, 1+len(EXPERTS)))
        negative = np.empty((*dimensions, 60, 1+len(EXPERTS)))
        for t, (_, parents, shared, mask) in enumerate(self.history):
            positive[t, :, :, 0] = parents[:, mask]-.5
            negative[t, :, :, 0] = parents[:, ~mask]-.5
            positive[t, :, :, 1:] = shared[:, mask].T[None, :, :]-.5
            negative[t, :, :, 1:] = shared[:, ~mask].T[None, :, :]-.5
        return positive, negative

    def predict(self, issue, orders, scores, data_cutoff, *, refit=False):
        if (not isinstance(issue, str) or not re.fullmatch(r'\d{7}', issue)
                or not isinstance(data_cutoff, str) or not re.fullmatch(r'\d{7}', data_cutoff)
                or data_cutoff >= issue or self.history and self.history[-1][0] > data_cutoff):
            raise ValueError('最小池预测存在前视数据或无效期号')
        parents = checked_ranks(orders, self.algorithms)
        shared = _scores(scores)
        if refit or self.fitted is None:
            periods = len(self.history)
            self.coefficients.fill(0.)
            self.coefficients[:, 0] = POLICY['parent_rank_prior']
            fit_ok, reason, iterations = False, 'insufficient_history', 0
            if periods >= POLICY['minimum_training_periods']:
                positive, negative = self.training_features()
                result = minimize(budget_loss, self.coefficients.ravel(), args=(positive, negative), jac=True,
                    method='L-BFGS-B', options={'maxiter': POLICY['maximum_iterations'], 'gtol': 1e-7, 'ftol': 1e-12})
                fit_ok = bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun))
                reason = None if fit_ok else 'optimizer_not_converged'
                iterations = int(result.nit)
                if fit_ok:
                    self.coefficients = result.x.reshape(self.coefficients.shape).copy()
            self.fitted = {'training_periods': periods,
                'training_first_issue': self.history[0][0] if periods else None,
                'training_cutoff': self.history[-1][0] if periods else None,
                'refit_issue': issue, 'fallback': not fit_ok,
                'fallback_reason': reason, 'iterations': iterations}
        signals = self.coefficients[:, :1]*(parents-.5)+self.coefficients[:, 1:]@(shared-.5)
        orders_out = {name: (list(orders[name]) if self.fitted['fallback'] else
                      rank_numbers(signals[i], self.config.seed, issue, POLICY['name']+':'+name))
                      for i, name in enumerate(self.algorithms)}
        return {'issue': issue, 'data_cutoff': data_cutoff, **self.fitted, 'rankings': orders_out,
                'coefficients': {name: dict(zip(('parent_rank', *EXPERTS), row.tolist()))
                                 for name, row in zip(self.algorithms, self.coefficients)},
                'score_kind': 'budget_rank_signal_not_probability', 'policy': dict(POLICY)}


@lru_cache(maxsize=64)
def uniform_size(target, probability):
    if type(target) is not int or target not in TARGETS or not 0 < probability < 1:
        raise ValueError('覆盖目标须为5/10/15/18/20号，参考覆盖水平须在0与1之间')
    total = comb(80, 20)
    for size in range(target, 81):
        favorable = sum(comb(size, h)*comb(80-size, 20-h)
                        for h in range(max(target, size-60), min(size, 20)+1))
        if favorable/total >= probability:
            return size


def calibrated_size(needs, target=20, probability=.8, *, limit=80):
    """Smallest prior-sample order statistic; no current outcome is accepted."""
    reference = uniform_size(target, probability)
    if type(limit) is not int or not 1 <= limit <= 80:
        raise ValueError('号码池上限须为1～80的整数')
    values = list(needs)[-POLICY['calibration_window']:]
    if any(type(n) is not int or not target <= n <= 80 for n in values):
        raise ValueError('校准样本须为有效的历史最小前缀')
    count = len(values)
    order = ceil((count+1)*probability)
    calibrated = count >= POLICY['minimum_calibration_periods']
    size = sorted(values)[order-1] if calibrated and order <= count else (80 if calibrated else reference)
    return {'size': min(size, limit), 'uncapped_size': size, 'pool_limit': limit,
            'capped': size > limit, 'target': target, 'reference_coverage': probability,
            'prior_coverage_at_size': sum(n <= min(size, limit) for n in values)/count if count else None,
            'calibration_periods': count, 'order_statistic': order if calibrated else None,
            'fallback': not calibrated, 'uniform_reference_size': reference,
            'method': 'prior_only_rolling_order_statistic',
            'coverage_guaranteed': False,
            'note': '参考覆盖水平是历史校准目标，不是下期保证；排序与时间分布变化可能导致漏号。'}
