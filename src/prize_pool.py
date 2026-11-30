"""Causal, fixed-size pools trained for a game's positive prize threshold.

The loss averages the negative log mass of successful subsets under weighted
sampling WITHOUT replacement. Its partition function contains only subsets of
the requested size. This is a training surrogate, not a winning probability.
Old deterministic generators and frozen research models remain independent.
"""
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from src import native
from src.compound_profile import outcome
from src.rank_focus import _draw, _scores
from src.research.audit import digest, history_digest, read_checked
from src.research.config import ResearchConfig
from src.research.engine import validate_history
from src.research.scoring import EXPERTS, rank_numbers, score_experts

GAMES = ((9, 10), (10, 10), (10, 11))
METHOD = 'prize_pool_v1'
POLICY = {
    'version': 1, 'name': METHOD,
    'objective': 'negative_log_positive_prize_mass_exact_cardinality',
    'l2_penalty': .5, 'coefficient_bound': 2.,
    'minimum_training_periods': 30, 'maximum_iterations': 60,
    'feature_center': .5, 'seed_search': False, 'parameter_search': False,
    'score_kind': 'prize_threshold_rank_signal_not_probability',
    'default_replacement_allowed': False, 'future_confirmation_required': True,
}


def prize_threshold(pick_n, size):
    if (pick_n, size) not in GAMES:
        raise ValueError('按玩法研究推荐仅支持选九10码、选十10码和选十11码')
    positive = [h for h in range(size+1) if outcome(pick_n, size, h)['positive_hit_prize']]
    threshold = min(positive)
    if positive != list(range(threshold, size+1)):
        raise ValueError('该玩法的正向命中奖档不满足单调阈值')
    return threshold


def _partition(weights, features, size):
    """Elementary symmetric polynomials and feature moments, batched by draw."""
    periods, count, dimensions = features.shape
    z = np.zeros((periods, size+1))
    moment = np.zeros((periods, size+1, dimensions))
    z[:, 0] = 1.
    for i in range(count):
        end = min(i+1, size)
        w = weights[:, i, None]
        # Copy the previous degree range: each number can enter a subset once.
        old_z = z[:, :end].copy()
        old_moment = moment[:, :end].copy()
        z[:, 1:end+1] += w*old_z
        moment[:, 1:end+1] += w[:, :, None]*(old_moment+old_z[:, :, None]*features[:, i, None, :])
    return z, moment


def prize_loss(beta, positive, negative, size, threshold, penalty=POLICY['l2_penalty']):
    """Exact finite-subset objective and analytic gradient; no Bernoulli shortcut."""
    beta = np.asarray(beta, dtype=float)
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    if (positive.ndim != 3 or negative.ndim != 3 or not len(positive)
            or positive.shape[0] != negative.shape[0]
            or positive.shape[2] != negative.shape[2] or beta.shape != (positive.shape[2],)
            or not 1 <= threshold <= min(size, positive.shape[1])
            or size > positive.shape[1]+negative.shape[1]
            or not all(np.isfinite(a).all() for a in (positive, negative, beta))):
        raise ValueError('中奖阈值损失的批次、特征或号码数无效')
    a, b = positive@beta, negative@beta
    shift = np.maximum(a.max(axis=1), b.max(axis=1))[:, None]
    zp, mp = _partition(np.exp(a-shift), positive, size)
    zn, mn = _partition(np.exp(b-shift), negative, size)
    mass = zp*zn[:, ::-1]
    moments = mp*zn[:, ::-1, None]+zp[:, :, None]*mn[:, ::-1]
    total = mass.sum(axis=1)
    successful = mass[:, threshold:].sum(axis=1)
    if (total <= 0).any() or (successful <= 0).any():
        raise ValueError('中奖阈值损失发生数值下溢')
    loss = float(np.mean(np.log(total)-np.log(successful)) + penalty*np.dot(beta, beta)/2)
    gradient = (moments.sum(axis=1)/total[:, None]
                - moments[:, threshold:].sum(axis=1)/successful[:, None]).mean(axis=0)+penalty*beta
    return loss, gradient


class PrizePoolRanker:
    def __init__(self, config, pick_n, size):
        self.config, self.pick_n, self.size = config, pick_n, size
        self.threshold = prize_threshold(pick_n, size)
        self.history = deque(maxlen=config.weight_window)
        self.coefficients = np.zeros(len(EXPERTS))
        self.fitted = None

    def observe(self, issue, scores, draw_numbers):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or (self.history and issue <= self.history[-1][0])):
            raise ValueError('推荐训练期号须严格递增')
        features = _scores(scores).T-POLICY['feature_center']
        draw = _draw(draw_numbers)
        hit = np.asarray([n in draw for n in range(1, 81)])
        self.history.append((issue, features[hit].copy(), features[~hit].copy()))

    def predict(self, issue, scores, data_cutoff, *, refit=False):
        if (not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit()
                or not isinstance(data_cutoff, str) or data_cutoff >= issue
                or (self.history and self.history[-1][0] > data_cutoff)):
            raise ValueError('推荐预测存在前视数据或无效期号')
        scores = _scores(scores)
        if refit or self.fitted is None:
            count = len(self.history)
            success, reason, iterations = False, 'insufficient_history', 0
            self.coefficients = np.zeros(len(EXPERTS))
            if count >= POLICY['minimum_training_periods']:
                positive = np.stack([r[1] for r in self.history])
                negative = np.stack([r[2] for r in self.history])
                fit = minimize(prize_loss, self.coefficients,
                    args=(positive, negative, self.size, self.threshold), jac=True,
                    method='L-BFGS-B', bounds=[(-POLICY['coefficient_bound'], POLICY['coefficient_bound'])]*len(EXPERTS),
                    options={'maxiter': POLICY['maximum_iterations'], 'ftol': 1e-12, 'gtol': 1e-7})
                success = bool(fit.success and np.isfinite(fit.fun) and np.isfinite(fit.x).all())
                reason = None if success else 'optimizer_not_converged'
                iterations = int(fit.nit)
                if success:
                    self.coefficients = fit.x.copy()
            self.fitted = {'training_periods': count,
                'training_first_issue': self.history[0][0] if count else None,
                'training_cutoff': self.history[-1][0] if count else None,
                'refit_issue': issue, 'fallback': not success, 'fallback_reason': reason,
                'iterations': iterations}
        signals = self.coefficients@(scores-POLICY['feature_center'])
        return {'issue': issue, 'data_cutoff': data_cutoff, **self.fitted,
            'pick_n': self.pick_n, 'pool_size': self.size, 'positive_prize_threshold': self.threshold,
            'ranking': rank_numbers(signals, self.config.seed, issue, METHOD),
            'coefficients': dict(zip(EXPERTS, self.coefficients.tolist())),
            'score_kind': POLICY['score_kind']}


def rolling_prize_forecasts(records, config=ResearchConfig(), games=GAMES):
    """Independent chronological reference; labels arrive after delivery."""
    validate_history(records)
    models = {f'{n}:{m}': PrizePoolRanker(config, n, m) for n, m in games}
    packed = native.pack_history(records) if native.available() else None
    for i in range(config.feature_window, len(records)):
        record = records[i]
        scores = score_experts(records[:i], config.feature_window,
                              packed=None if packed is None else packed[:i])
        if i >= config.warmup:
            yield {'issue': record.issue, 'data_cutoff': records[i-1].issue,
                'games': {name: model.predict(record.issue, scores, records[i-1].issue,
                    refit=(i-config.warmup) % config.refit_interval == 0)
                    for name, model in models.items()}}
        for model in models.values():
            model.observe(record.issue, scores, record.numbers)


@lru_cache(maxsize=12)
def _next_cached(history, issue, pick_n, size, config):
    model = PrizePoolRanker(config, pick_n, size)
    if len(history) < config.warmup:
        return {'issue': issue, 'data_cutoff': history[-1].issue if history else None,
            'fallback': True, 'fallback_reason': 'insufficient_history', 'ranking': None,
            'training_periods': 0, 'training_cutoff': None,
            'positive_prize_threshold': model.threshold}
    records = list(history)
    refit = config.warmup+(len(records)-config.warmup)//config.refit_interval*config.refit_interval
    packed = native.pack_history(records) if native.available() else None
    for i in range(max(config.feature_window, refit-config.weight_window), refit):
        scores = score_experts(records[:i], config.feature_window,
                              packed=None if packed is None else packed[:i])
        model.observe(records[i].issue, scores, records[i].numbers)
    scores = score_experts(records, config.feature_window, packed=packed)
    result = model.predict(issue, scores, records[-1].issue, refit=True)
    # The refit schedule depends on the causal prefix, not the requested future label.
    result['refit_history_count'] = refit
    result['refit_issue'] = records[refit].issue if refit < len(records) else issue
    return result


def forecast_prize_pool(records, issue, pick_n, size, seed=886688, config=None):
    if not isinstance(issue, str) or len(issue) != 7 or not issue.isdigit():
        raise ValueError('推荐期号须为7位数字')
    history = tuple(r for r in records if r.issue < issue)
    if history:
        validate_history(list(history))
    config = config or ResearchConfig(seed=seed)
    # Cached results are internal; callers must not mutate subsequent forecasts.
    from copy import deepcopy
    result = deepcopy(_next_cached(history, issue, pick_n, size, config))
    result.update(pick_n=pick_n, pool_size=size,
                  history_count=len(history), history_sha256=history_digest(history),
                  policy=dict(POLICY), config=config.to_dict(), method=METHOD,
                  default_replacement_allowed=False,
                  validation=validation_summary(pick_n, size, config),
                  note='按玩法正向命中奖档训练的研究推荐；未验证预测优势，评分不是中奖概率。')
    return result


def validation_summary(pick_n, size, config):
    path = Path(__file__).parent/'web/static/research/prize-pool-v1.json'
    missing = {'available': False, 'historical_pass': False, 'default_replacement_allowed': False}
    if not path.exists():
        return missing
    envelope = read_checked(path)
    report = envelope['payload']
    if report['policy'] != POLICY or digest(report['config']) != digest(config.to_dict()):
        return {**missing, 'reason': 'different_model_configuration'}
    game = report['games'][f'{pick_n}:{size}']
    return {'available': True, 'source_sha256': envelope['sha256'],
        'first_issue': report['first_issue'], 'last_issue': report['last_issue'],
        'periods': report['periods'], 'historical_pass': game['gate']['historical_pass'],
        'default_replacement_allowed': False,
        'candidate': game['strategies'][METHOD], 'legacy_per_issue': game['strategies']['per_issue'],
        'primary_comparison': game['inference']['comparisons']['positive_hit_prize/minus_per_issue'],
        'scope': report['protocol']['scope']}


def apply_prize_pool(plan, records, *, forecast=None):
    """Replace membership only, preserving the exact ticket geometry and budget."""
    from src.play_plans import NumberMode, PlayMode
    if plan.number_mode != NumberMode.PER_ISSUE:
        raise ValueError('按玩法研究推荐须选择按期换号；长期守号请使用原确定性选号')
    if plan.mode == PlayMode.COMPOUND:
        size = len(plan.compound_numbers)
    elif plan.mode == PlayMode.SINGLE_MULTI and plan.pick_n == 10 and plan.bet_count == 1:
        size = 10
    else:
        raise ValueError('按玩法研究推荐仅支持选九10码完整复式、选十10码单式和选十11码完整复式')
    prize_threshold(plan.pick_n, size)
    baseline = plan.expanded_tickets()
    meta = forecast or forecast_prize_pool(records, plan.issue, plan.pick_n, size, plan.master_seed)
    if meta['issue'] != plan.issue or (meta['data_cutoff'] and meta['data_cutoff'] >= plan.issue):
        raise ValueError('推荐来源与方案期号不一致')
    if not meta['fallback']:
        pool = sorted(meta['ranking'][:size])
        if plan.mode == PlayMode.COMPOUND:
            plan.compound_numbers = pool
        else:
            plan.tickets = [pool]
    plan.strategy_name += ':'+METHOD
    plan.rationale += (f'；按玩法研究推荐，训练目标为池内至少中{meta["positive_prize_threshold"]}个的正向命中奖；'
                       '无已验证预测优势'+('；训练不足或失败，保留原确定性号码' if meta['fallback'] else ''))
    return {**meta, 'basis': 'prize_pool', 'baseline_tickets': baseline,
        'selected_numbers': sorted({n for t in plan.expanded_tickets() for n in t}),
        'selection_method': METHOD}


def pool_evidence(meta):
    if not meta or meta.get('fallback'):
        return None
    ranking = meta['ranking']
    selected = set(meta['selected_numbers'])
    return [{'number': n, 'fusion_rank': ranking.index(n)+1,
             'in_candidate_pool': n in selected,
             'reason': 'ticketed' if n in selected else 'below_candidate_cutoff'}
            for n in range(1, 81)]
