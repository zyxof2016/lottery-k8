"""Explain archived scores and outcome concentration without fitting or selecting models."""
from collections import Counter
from math import isfinite


def score_evidence(probabilities, ranking, size):
    if probabilities is None:
        return {'available': False, 'note': '原档案未记录边际估计，不能补造分值或同分依据。'}, {}
    if (not isinstance(probabilities, list) or len(probabilities) != 80
            or any(type(p) not in (int, float) or not isfinite(p) or not 0 < p < 1 for p in probabilities)
            or abs(sum(probabilities) - 20) > 1e-8):
        raise ValueError('冻结边际估计须为80个有限值且总和为20')
    if any(probabilities[a-1] < probabilities[b-1] for a, b in zip(ranking, ranking[1:])):
        raise ValueError('冻结边际估计与原排名不一致')
    counts = Counter(probabilities); groups = {}; offset = 0
    for value in sorted(counts, reverse=True):
        count = counts[value]
        groups[value] = {'score_estimate': value, 'score_tie_count': count,
            'score_tie_first_rank': offset+1, 'score_tie_last_rank': offset+count}
        offset += count
    boundary = groups[probabilities[ranking[size-1]-1]]
    selected_from_tie = size-boundary['score_tie_first_rank']+1
    return {'available': True, 'kind': 'uncalibrated_model_marginal_estimate',
        'minimum': min(probabilities), 'maximum': max(probabilities),
        'unique_values': len(counts), 'flat': len(counts) == 1,
        'boundary': {**boundary, 'selected_from_tie': selected_from_tie,
                     'cuts_tie_group': selected_from_tie < boundary['score_tie_count']},
        'note': ('80号估计完全相同；原排名只体现冻结时的同分破局，不能将前列解释为更高估计。'
                 if len(counts) == 1 else
                 '分值来自原冻结文件；同分沿用原破局顺序，非等分也不代表已证明预测优势。')
                + '边际估计未经概率校准，不能当作已验证的中奖概率。'}, {
        number: groups[probabilities[number-1]] for number in ranking}


def stability_summary(key, rows):
    """Use only the eligible common records supplied by the review aggregator."""
    rows = sorted(rows, key=lambda row: row['issue'])
    complete = all(r['summary']['prize_complete'] for r in rows)
    prizes = [r['summary']['total_prize'] for r in rows] if complete else None
    total = sum(prizes) if complete else None
    trace = []
    for row in rows:
        winning = [t for t in row['tickets'] if t['result'] in ('fixed_prize', 'floating_top')]
        positive = any(t['hits'] > 0 for t in winning)
        trace.append({'issue': row['issue'], 'hits': row['summary']['covered_winner_count'],
            'any_prize': bool(winning), 'positive_hit_prize': positive,
            'zero_hit_prize_only': bool(winning) and not positive,
            'total_prize': row['summary']['total_prize'], 'cost': row['summary']['cost'],
            'score_flat': row.get('score_evidence', {}).get('flat'),
            'source_sha256': row['source_sha256']})
    return {'key': key, 'label': rows[0]['label'], 'size': rows[0]['size'], 'periods': len(rows),
        'minimum_hits': min(r['hits'] for r in trace), 'maximum_hits': max(r['hits'] for r in trace),
        'any_prize_periods': sum(r['any_prize'] for r in trace),
        'positive_hit_prize_periods': sum(r['positive_hit_prize'] for r in trace),
        'zero_hit_prize_only_periods': sum(r['zero_hit_prize_only'] for r in trace),
        'score_evidence_periods': sum(r['score_flat'] is not None for r in trace),
        'flat_score_periods': sum(r['score_flat'] is True for r in trace),
        'maximum_period_prize': max(prizes) if complete else None,
        'maximum_prize_share': max(prizes)/total if complete and total > 0 else None,
        'rows': trace, 'scope': 'actual_eligible_periods_descriptive_only_not_confirmation'}
