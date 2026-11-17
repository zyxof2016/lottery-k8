"""Causal pairwise logistic ranking; original forecasts and pools stay untouched."""
from collections import deque

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.rank_focus import _scores, _draw
from src.research.scoring import EXPERTS, rank_numbers

POLICY = {'version': 1, 'name': 'pairwise_rank_v1', 'objective': 'within_draw_winner_vs_nonwinner_logistic',
          'l2_penalty': .05, 'minimum_training_periods': 30, 'maximum_iterations': 60,
          'pairs_per_period': 1200, 'score_kind': 'pairwise_rank_signal_not_probability',
          'primary_metric': 'top20_hits', 'secondary_metric': 'minimum_prefix_for_all',
          'minimum_effect': .2, 'seed_search': False, 'parameter_search': False,
          'default_replacement_allowed': False}


def pairwise_loss(beta, differences, penalty=POLICY['l2_penalty']):
    """Average pair cross-entropy and exact gradient, with signed ridge weights."""
    margins = differences @ beta
    loss = float(np.logaddexp(0., -margins).mean() + penalty*np.dot(beta, beta)/2)
    gradient = -(differences.T @ expit(-margins))/len(differences) + penalty*beta
    return loss, gradient


class PairwiseRanker:
    def __init__(self, config):
        self.config = config
        self.history = deque(maxlen=config.weight_window)
        self.coefficients = np.zeros(len(EXPERTS))
        self.fitted = None

    def observe(self, issue, scores, draw_numbers):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or (self.history and issue <= self.history[-1][0])):
            raise ValueError('成对排序训练期号须严格递增')
        x = _scores(scores).T.copy()
        winners = _draw(draw_numbers)
        y = np.asarray([n in winners for n in range(1, 81)])
        # Keep each number's features once, rather than repeating them in 1200
        # pairs. The exact original pair order is reconstructed only at refit.
        self.history.append((issue, x[y], x[~y]))

    def _training_pairs(self):
        pairs = np.empty((len(self.history)*POLICY['pairs_per_period'], len(EXPERTS)))
        for i, (_, positive, negative) in enumerate(self.history):
            block = pairs[i*1200:(i+1)*1200].reshape(20, 60, len(EXPERTS))
            np.subtract(positive[:, None, :], negative[None, :, :], out=block)
        return pairs

    def predict(self, issue, scores, data_cutoff, *, refit=False):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or data_cutoff >= issue or (self.history and self.history[-1][0] > data_cutoff)):
            raise ValueError('成对排序预测存在前视数据或无效期号')
        scores = _scores(scores)
        if refit or self.fitted is None:
            periods = len(self.history)
            fit_ok = periods >= POLICY['minimum_training_periods']
            reason = 'insufficient_history'
            iterations = 0
            self.coefficients = np.zeros(len(EXPERTS))
            if fit_ok:
                pairs = self._training_pairs()
                result = minimize(pairwise_loss, self.coefficients, args=(pairs,), jac=True,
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
        signals = self.coefficients @ (scores-.5)
        return {'issue': issue, 'data_cutoff': data_cutoff, **self.fitted,
            'ranking': rank_numbers(signals, self.config.seed, issue, POLICY['name']),
            'scores': signals.tolist(), 'coefficients': dict(zip(EXPERTS, self.coefficients.tolist())),
            'score_kind': POLICY['score_kind'], 'policy': dict(POLICY)}
