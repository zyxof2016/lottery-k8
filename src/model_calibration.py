"""Score only the probabilities retained in verified prospective publications."""
from math import fsum, isfinite, log, log1p

from src.prospective_review import MODELS
from src.research.audit import digest

UNIFORM_BRIER = .1875
UNIFORM_LOG_LOSS = -(.25*log(.25)+.75*log(.75))


def _model_row(row, period):
    if row['family'] != 'number_model' or row['size'] != 20 or row['issue'] != period['issue']:
        raise ValueError('评分审计须使用同一期原始选号模型')
    ranked = sorted(row['ranked_numbers'], key=lambda r: r['rank'])
    if (len(ranked) != 80 or {r['number'] for r in ranked} != set(range(1, 81))
            or [r['rank'] for r in ranked] != list(range(1, 81))):
        raise ValueError('评分审计缺少完整冻结排名')
    draw = None if period['draw_numbers'] is None else set(period['draw_numbers'])
    if draw is not None and (len(draw) != 20 or any(type(n) is not int or not 1 <= n <= 80 for n in draw)):
        raise ValueError('评分审计须核对20个有效开奖号')
    for number in ranked:
        expected = None if draw is None else number['number'] in draw
        if number['draw_hit'] is not expected:
            raise ValueError('评分审计标签与实际开奖不一致')
    scores = [r.get('score_estimate') for r in ranked]
    available = any(p is not None for p in scores)
    if available and (any(type(p) not in (int, float) or not isfinite(p) or not 0 < p < 1 for p in scores)
            or abs(fsum(scores)-20) > 1e-8 or any(a < b for a, b in zip(scores, scores[1:]))):
        raise ValueError('冻结评分无效或与原排名不一致')
    brier = loss = None
    if available and draw is not None:
        y = [int(r['number'] in draw) for r in ranked]
        brier = fsum((p-a)**2 for p, a in zip(scores, y))/80
        loss = -fsum(a*log(p)+(1-a)*log1p(-p) for p, a in zip(scores, y))/80
    return {'source_sha256': row['source_sha256'], 'raw_file': row['raw_file'],
        'scores_available': available, 'flat': len(set(scores)) == 1 if available else None,
        'minimum': min(scores) if available else None, 'maximum': max(scores) if available else None,
        'unique_scores': len(set(scores)) if available else None,
        'top11_numbers': [r['number'] for r in ranked[:11]],
        'top11_hits': None if draw is None else sum(r['number'] in draw for r in ranked[:11]),
        'brier': brier, 'log_loss': loss}


def calibration_review(report):
    periods = []
    for period in report['periods']:
        source_rows = {}
        for name in MODELS:
            matches = [r for r in period['rows'] if r['key'] == 'number:'+name+':20']
            if len(matches) > 1:
                raise ValueError('同一期存在重复评分来源')
            if matches:
                source_rows[name] = matches[0]
        if not source_rows:
            continue
        if len({r['source_sha256'] for r in source_rows.values()}) != 1:
            raise ValueError('评分共同期混入不同的原始发布来源')
        details = {name: _model_row(row, period) for name, row in source_rows.items()}
        reasons = []
        if set(source_rows) != set(MODELS):
            reasons.append('缺少固定模型，未组成完整共同期')
        if any(not r['timing_eligible'] for r in source_rows.values()):
            reasons.append('事前签署或历史前缀未通过校验')
        if any(not r['scores_available'] for r in details.values()):
            reasons.append('原档案未保留完整概率，不补造评分')
        pending = period['status'] == 'pending'
        if pending != (period['draw_numbers'] is None):
            raise ValueError('评分审计开奖状态不一致')
        if not pending and any(not r['eligible'] for r in source_rows.values()):
            reasons.append('原模型记录未纳入有效统计')
        periods.append({'issue': period['issue'], 'status': period['status'],
            'included': not pending and not reasons, 'exclusion_reasons': reasons,
            'models': details})
    included = sorted((p for p in periods if p['included']), key=lambda p: p['issue'])
    summaries = []
    for name, label in MODELS.items():
        rows = [p['models'][name] for p in included]
        n = len(rows)
        brier = fsum(r['brier'] for r in rows)/n if n else None
        loss = fsum(r['log_loss'] for r in rows)/n if n else None
        summaries.append({'key': name, 'label': label, 'periods': n,
            'mean_brier': brier, 'brier_delta_from_uniform': None if n == 0 else brier-UNIFORM_BRIER,
            'mean_log_loss': loss, 'log_loss_delta_from_uniform': None if n == 0 else loss-UNIFORM_LOG_LOSS,
            'mean_top11_hits': fsum(r['top11_hits'] for r in rows)/n if n else None,
            'flat_score_periods': sum(r['flat'] for r in rows),
            'trace': [{'issue': p['issue'], **p['models'][name]} for p in included]})
    payload = {'schema_version': 1, 'available': bool(periods),
        'prospective_content_sha256': report.get('content_sha256'),
        'common_periods': len(included), 'common_issues': [p['issue'] for p in included],
        'pending_periods': sum(p['status'] == 'pending' and not p['exclusion_reasons'] for p in periods),
        'unscored_settled_periods': sum(p['status'] == 'settled' and not p['included'] for p in periods),
        'periods': periods, 'summaries': summaries,
        'uniform_reference': {'brier': UNIFORM_BRIER, 'log_loss': UNIFORM_LOG_LOSS, 'expected_top11_hits': 2.75},
        'promotion_allowed': False, 'inference': None,
        'note': '只使用三模型全部具备原冻结概率、且事前校验通过的共同已开奖期。'
                '每期80号合为一个观察单位，20/30/40号档不重复计样本。'
                '损失越低越好；整体评分更低不代表前11号或头奖更强。'
                '原概率缺失、待开奖与排除期均不记0分，短期结果不自动切换模型。'}
    return {**payload, 'content_sha256': digest(payload)}
