"""Coverage targets under uniform 20-of-80 draws, without a predictor claim."""
from functools import lru_cache
from math import ceil, comb

SIZES = (20, 25, 30, 35, 40, 50, 60, 70)
TARGETS = (10, 15, 18, 20)
CONFIDENCE = (50, 80, 90, 95)


def uniform_tail(size, target):
    if type(size) is not int or not 1 <= size <= 80:
        raise ValueError('不同号码数须为1～80整数')
    if type(target) is not int or not 1 <= target <= 20:
        raise ValueError('覆盖目标须为1～20个开奖号')
    return sum(comb(size, h) * comb(80 - size, 20 - h)
               for h in range(max(target, size - 60), min(size, 20) + 1)) / comb(80, 20)


@lru_cache(maxsize=1)
def coverage_target_report():
    probabilities = {size: {str(t): uniform_tail(size, t) for t in TARGETS}
                     for size in range(1, 71)}
    requirements = {}
    for target in TARGETS:
        requirements[str(target)] = {}
        for percentage in CONFIDENCE:
            size = next((n for n in range(1, 71)
                         if probabilities[n][str(target)] >= percentage / 100), None)
            available = next((n for n in SIZES if size is not None and n >= size), None)
            requirements[str(target)][str(percentage)] = {
                'minimum_size': size, 'available_size': available,
                'minimum_bets': None if size is None else ceil(size / 10),
                'available_bets': None if available is None else ceil(available / 10),
                'available_cost': None if available is None else 2 * ceil(available / 10),
                'available_probability': None if available is None else probabilities[available][str(target)],
                'attainable_within_70': size is not None,
                'maximum_reference_probability_within_70': probabilities[70][str(target)],
            }
    return {
        'schema_version': 1, 'scope': 'uniform_reference_not_model_confidence',
        'maximum_size': 70, 'targets': list(TARGETS), 'percentages': list(CONFIDENCE),
        'options': [{'size': n, 'bets': ceil(n / 10), 'cost': 2 * ceil(n / 10),
                     'expected_hits': n / 4, 'expected_draw_recall': n / 80,
                     'guaranteed_minimum_hits': max(0, n - 60),
                     'repeated_positions': 10 * ceil(n / 10) - n,
                     'probabilities': probabilities[n]} for n in SIZES],
        'requirements': requirements,
        'note': '按均匀20/80开奖，用超几何分布精确计算。概率是假设下的参考，'
                '不是模型置信度或中奖承诺；未验证的交集、投票、重复组票不能据此提高同号数概率。'
                '增加注数只有扩大不同号码并集才增加此覆盖参考；逐注中奖及奖金另算。'
                '球数上限70，无法满足的目标显示不可达，不推荐80号全包。',
    }
