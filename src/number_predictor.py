"""Fixed causal number-prediction candidates, separate from production fusion.

Estimates target the next draw's 80 marginal probabilities. The common
20/80 intercept constraint is arithmetic, not a claim of validated calibration.
"""
from collections import deque

import numpy as np

from src.research.scoring import rank_numbers

POLICY = {
    'version': 1, 'candidates': ['marginal_eb', 'pooled_logistic', 'transition_ridge'],
    'training_window': 365, 'feature_windows': [7, 30, 120],
    'logistic_penalty_per_row': .01, 'logistic_max_iterations': 8,
    'transition_penalty_per_period': 1., 'minimum_training_periods': 50,
    'tie_tag': 'number_accuracy_v1_shared_ties',
    'probability_kind': 'model_marginal_estimate_not_validated_probability',
}


def _draw(numbers):
    values = list(numbers)
    if (len(values) != 20 or len(set(values)) != 20
            or any(type(n) is not int or not 1 <= n <= 80 for n in values)):
        raise ValueError('训练标签须为20个不同的1～80号码')
    y = np.zeros(80)
    y[np.asarray(values)-1] = 1
    return y


def _sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


def constrained_probabilities(logits):
    values = np.asarray(logits, dtype=float)
    if values.shape != (80,) or not np.isfinite(values).all():
        raise ValueError('需要80个有限预测信号')
    values = values - values.mean()
    lo, hi = -float(np.max(values))-30, -float(np.min(values))+30
    for _ in range(48):
        midpoint = (lo+hi)/2
        if _sigmoid(values+midpoint).sum() > 20:
            hi = midpoint
        else:
            lo = midpoint
    return _sigmoid(values+(lo+hi)/2)


class NumberPredictor:
    """Bounded training memory; observe receives labels only after prediction."""
    def __init__(self, seed=886688):
        self.seed = seed
        self.draws = deque(maxlen=POLICY['training_window'])
        self.training = deque(maxlen=POLICY['training_window'])
        self.counts = np.zeros(80)
        self.periods = 0
        self.last_issue = None
        self.beta = np.zeros(6)
        self.transition = np.zeros((80, 80))
        self.transition_mean = np.full(80, .25)
        self.fitted = None

    def _prior(self):
        if not self.periods:
            return np.full(80, .25), 0.
        rates = self.counts/self.periods
        noise = .25*.75/self.periods
        signal = max(0., float(np.var(rates, ddof=1))-noise*80/79)
        shrink = signal/(signal+noise)
        return .25+shrink*(rates-.25), shrink

    def _features(self):
        rows = np.asarray(self.draws)
        age = np.full(80, self.periods, dtype=float)
        unseen = np.ones(80, dtype=bool)
        for j, draw in enumerate(reversed(self.draws)):
            fresh = (draw > 0) & unseen
            age[fresh] = j
            unseen[fresh] = False
            if not unseen.any():
                break
        # Capped omission is an explicit feature choice; the global counts
        # and original production scorer continue to retain their own history.
        age = np.minimum(age, POLICY['training_window'])
        frequency = []
        for width in POLICY['feature_windows']:
            n = min(len(rows), width)
            frequency.append((rows[-n:].mean(axis=0)-.25)/np.sqrt(.25*.75/n))
        return np.column_stack((np.ones(80), (rows[-1]-.25)/np.sqrt(.25*.75),
                                *frequency, np.log1p(age)/2))

    def observe(self, issue, numbers):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or (self.last_issue is not None and issue <= self.last_issue)):
            raise ValueError('标签期号须为严格递增的7位数字')
        y = _draw(numbers)
        if self.draws:
            prior, _ = self._prior()
            offset = np.log(prior/(1-prior))
            self.training.append((issue, self._features(), self.draws[-1].copy(), y, offset))
        self.draws.append(y)
        self.counts += y
        self.periods += 1
        self.last_issue = issue

    def _fit(self, issue):
        entries = list(self.training)
        count = len(entries)
        self.beta = np.zeros(6)
        self.transition = np.zeros((80, 80))
        if count >= POLICY['minimum_training_periods']:
            x = np.concatenate([r[1] for r in entries])
            y = np.concatenate([r[3] for r in entries])
            offset = np.concatenate([r[4] for r in entries])
            penalty = np.full(6, POLICY['logistic_penalty_per_row']*len(y))
            penalty[0] = 0
            for _ in range(POLICY['logistic_max_iterations']):
                p = _sigmoid(offset+x@self.beta)
                hessian = x.T@((p*(1-p))[:, None]*x)+np.diag(penalty+1e-8)
                step = np.linalg.solve(hessian, x.T@(p-y)+penalty*self.beta)
                self.beta -= step
                if np.max(np.abs(step)) < 1e-8:
                    break
            lag = np.asarray([r[2] for r in entries])
            targets = np.asarray([r[3] for r in entries])
            self.transition_mean = lag.mean(axis=0)
            centered = lag-self.transition_mean
            self.transition = np.linalg.solve(
                centered.T@centered+np.eye(80)*POLICY['transition_penalty_per_period']*count,
                centered.T@(targets-targets.mean(axis=0)))
        self.fitted = {'training_periods': count,
            'training_first_issue': entries[0][0] if entries else None,
            'training_cutoff': entries[-1][0] if entries else None,
            'refit_issue': issue, 'fallback': count < POLICY['minimum_training_periods']}

    def predict(self, issue, *, refit=False):
        if (not self.draws or not isinstance(issue, str) or len(issue) != 7
                or not issue.isdigit() or issue <= self.last_issue):
            raise ValueError('预测期须晚于全部已观察标签')
        if refit or self.fitted is None:
            self._fit(issue)
        prior, shrink = self._prior()
        logits = np.log(prior/(1-prior))
        probabilities = {
            'marginal_eb': prior,
            'pooled_logistic': constrained_probabilities(logits+self._features()@self.beta),
            'transition_ridge': constrained_probabilities(logits+
                (self.draws[-1]-self.transition_mean)@self.transition/(.25*.75)),
        }
        return {'issue': issue, 'data_cutoff': self.last_issue, **self.fitted,
            'marginal_training_cutoff': self.last_issue,
            'observed_periods': self.periods, 'marginal_shrinkage': shrink,
            'probability_kind': POLICY['probability_kind'],
            'models': {name: {'probabilities': p.tolist(),
                'ranking': rank_numbers(p, self.seed, issue, POLICY['tie_tag'])}
                for name, p in probabilities.items()}}
