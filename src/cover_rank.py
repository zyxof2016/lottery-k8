"""Causal ranking aimed at a shorter pool that still contains every winning number.

The training loss is convex in the coefficients. For each past draw it computes
the mean pairwise softplus of every winning number against the other sixty, then
takes a log-sum-exp across the twenty winners. Equal winner losses reduce to the
ordinary pairwise loss. A winner left behind receives more of the gradient, because
that number sets the shortest prefix covering all twenty. The signal is not a
calibrated probability, and the integer prefix itself is not the loss.
"""
from collections import deque

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.rank_focus import _draw, _scores
from src.research.scoring import EXPERTS, rank_numbers

POLICY = {'version': 1, 'name': 'cover_rank_v1', 'objective': 'soft_worst_winner_pairwise',
          'l2_penalty': .05, 'minimum_training_periods': 30, 'maximum_iterations': 60,
          'score_kind': 'cover_rank_signal_not_probability',
          'primary_metric': 'minimum_prefix_for_all', 'minimum_effect_balls': 1.,
          'seed_search': False, 'parameter_search': False, 'default_replacement_allowed': False}


def _centered(positive, negative):
    positive = np.asarray(positive, dtype=float)
    negative = np.asarray(negative, dtype=float)
    if (positive.ndim != 3 or negative.ndim != 3 or positive.shape[0] != negative.shape[0]
            or positive.shape[1:] != (20, len(EXPERTS)) or negative.shape[1:] != (60, len(EXPERTS))):
        raise ValueError('全覆盖损失需要逐期的20个开出号和60个未开出号特征')
    return positive - .5, negative - .5


def _per_winner_loss(beta, positive, negative):
    """Mean softplus of each winner against every non-winner. Shape (periods, 20)."""
    centered_pos, centered_neg = _centered(positive, negative)
    gaps = (centered_neg @ beta)[:, None, :] - (centered_pos @ beta)[:, :, None]
    return np.logaddexp(0., gaps).mean(axis=2), gaps, centered_pos, centered_neg


def worst_winner_weights(beta, positive, negative):
    """Softmax over winners of their pairwise losses. Larger means harder to cover."""
    per_winner, _, _, _ = _per_winner_loss(beta, positive, negative)
    peak = per_winner.max(axis=1, keepdims=True)
    shifted = np.exp(per_winner - peak)
    return shifted / shifted.sum(axis=1, keepdims=True)


def cover_loss(beta, positive, negative, penalty=POLICY['l2_penalty']):
    """Average soft-worst-winner loss and its exact gradient."""
    per_winner, gaps, centered_pos, centered_neg = _per_winner_loss(beta, positive, negative)
    peak = per_winner.max(axis=1, keepdims=True)
    shifted = np.exp(per_winner - peak)
    normalizer = shifted.sum(axis=1, keepdims=True)
    weights = shifted / normalizer
    loss = float((peak + np.log(normalizer)).mean() + penalty * np.dot(beta, beta) / 2)
    slope = expit(gaps) / negative.shape[1]
    winner_grad = -(weights * slope.sum(axis=2))
    other_grad = np.matmul(weights[:, None, :], slope).squeeze(1)
    gradient = (np.matmul(winner_grad[:, None, :], centered_pos).sum(axis=0)
                + np.matmul(other_grad[:, None, :], centered_neg).sum(axis=0))
    gradient = np.asarray(gradient, dtype=float).reshape(-1) / len(positive) + penalty * beta
    return loss, gradient


class CoverRanker:
    def __init__(self, config):
        self.config = config
        self.history = deque(maxlen=config.weight_window)
        self.coefficients = np.zeros(len(EXPERTS))
        self.fitted = None

    def observe(self, issue, scores, draw_numbers):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or (self.history and issue <= self.history[-1][0])):
            raise ValueError('全覆盖排序训练期号须严格递增')
        values = _scores(scores).T.copy()
        winners = np.asarray([n in _draw(draw_numbers) for n in range(1, 81)])
        self.history.append((issue, values[winners], values[~winners]))

    def _batches(self):
        positive = np.stack([item[1] for item in self.history])
        negative = np.stack([item[2] for item in self.history])
        return positive, negative

    def predict(self, issue, scores, data_cutoff, *, refit=False):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or data_cutoff >= issue or (self.history and self.history[-1][0] > data_cutoff)):
            raise ValueError('全覆盖排序预测存在前视数据或无效期号')
        scores = _scores(scores)
        if refit or self.fitted is None:
            periods = len(self.history)
            fit_ok = periods >= POLICY['minimum_training_periods']
            reason = 'insufficient_history'
            iterations = 0
            self.coefficients = np.zeros(len(EXPERTS))
            if fit_ok:
                positive, negative = self._batches()
                result = minimize(cover_loss, self.coefficients, args=(positive, negative), jac=True,
                    method='L-BFGS-B', options={'maxiter': POLICY['maximum_iterations'], 'gtol': 1e-7, 'ftol': 1e-12})
                fit_ok = bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun))
                if fit_ok:
                    self.coefficients = result.x.copy()
                    reason = None
                else:
                    reason = 'optimizer_not_converged'
                iterations = int(result.nit)
            self.fitted = {'training_periods': periods,
                'training_first_issue': self.history[0][0] if periods else None,
                'training_cutoff': self.history[-1][0] if periods else None,
                'refit_issue': issue, 'fallback': not fit_ok, 'fallback_reason': reason,
                'iterations': iterations}
        signals = self.coefficients @ (scores - .5)
        return {'issue': issue, 'data_cutoff': data_cutoff, **self.fitted,
            'ranking': rank_numbers(signals, self.config.seed, issue, POLICY['name']),
            'scores': signals.tolist(), 'coefficients': dict(zip(EXPERTS, self.coefficients.tolist())),
            'score_kind': POLICY['score_kind'], 'policy': dict(POLICY)}
