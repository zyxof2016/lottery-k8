"""Read-only same-budget coverage attribution against the frozen uniform pool."""
from collections import defaultdict
from functools import lru_cache
from math import comb, sqrt

from src.prospective_review import MODELS, SIZES
from src.research.audit import digest


@lru_cache(maxsize=128)
def difference_counts(swapped, universe=80, drawn=20):
    """Counts for hits(A-only) minus hits(B-only), with equal-size pools."""
    if (any(type(x) is not int for x in (swapped, universe, drawn))
            or not 0 <= drawn <= universe or not 0 <= 2*swapped <= universe):
        raise ValueError('Invalid sampling dimensions')
    counts = defaultdict(int)
    rest = universe - 2*swapped
    for a in range(min(swapped, drawn)+1):
        for b in range(min(swapped, drawn-a)+1):
            remaining = drawn-a-b
            if 0 <= remaining <= rest:
                counts[a-b] += comb(swapped, a)*comb(swapped, b)*comb(rest, remaining)
    return tuple(sorted(counts.items()))


def uniform_interval(swapped):
    counts = difference_counts(swapped)
    denominator = comb(80, 20)
    cumulative = 0
    lower = upper = None
    for delta, count in counts:
        cumulative += count
        if lower is None and cumulative*40 >= denominator:
            lower = delta
        if upper is None and cumulative*40 >= 39*denominator:
            upper = delta
    if cumulative != denominator:
        raise ValueError('Incomplete uniform difference distribution')
    return {'lower': lower, 'upper': upper, 'expected_delta': 0,
            'standard_deviation': sqrt(30*swapped/79),
            'scope': 'single_period_fixed_pools_uniform_20_of_80_not_a_prediction'}


def _numbers(row, issue, size):
    numbers = row['pool']['numbers']
    if (row['issue'] != issue or row['size'] != size or len(numbers) != size
            or len(set(numbers)) != size
            or any(type(n) is not int or not 1 <= n <= 80 for n in numbers)):
        raise ValueError('Paired coverage needs complete original equal-size pools')
    return set(numbers)


def coverage_pair_review(report):
    if 'delivery' in report:
        raise ValueError('Pair audit requires the complete verified report')
    periods = []
    groups = defaultdict(list)
    identities = set()
    for period in report['periods']:
        issue = period['issue']
        if issue in identities:
            raise ValueError('Duplicate paired period')
        identities.add(issue)
        draw = period['draw_numbers']
        if (period['status'] == 'pending') != (draw is None):
            raise ValueError('Paired draw status mismatch')
        if draw is not None and (len(draw) != 20 or len(set(draw)) != 20
                or any(type(n) is not int or not 1 <= n <= 80 for n in draw)):
            raise ValueError('Invalid paired draw')
        rows = period['rows']
        by_key = {r['key']: r for r in rows}
        if len(by_key) != len(rows):
            raise ValueError('Duplicate paired source')
        details = []
        for size in SIZES:
            reference = by_key.get(f'uniform:{size}')
            if reference is None:
                continue
            b = _numbers(reference, issue, size)
            for key in (f'model:{size}', *(f'number:{name}:{size}' for name in MODELS)):
                candidate = by_key.get(key)
                if candidate is None:
                    continue
                a = _numbers(candidate, issue, size)
                if candidate['summary']['cost'] != reference['summary']['cost']:
                    raise ValueError('Paired budgets differ')
                timing = candidate['timing_eligible'] and reference['timing_eligible']
                included = draw is not None and timing and candidate['eligible'] and reference['eligible']
                if draw is None and (candidate['eligible'] or reference['eligible']):
                    raise ValueError('Pending pair cannot be scored')
                rescued = lost = shared_hits = a_hits = b_hits = delta = None
                if draw is not None:
                    winners = set(draw)
                    for source, numbers in ((candidate, a), (reference, b)):
                        if source['summary']['covered_winner_count'] != len(numbers & winners):
                            raise ValueError('Paired coverage differs from the verified source')
                    if included:
                        rescued = sorted((a-b) & winners); lost = sorted((b-a) & winners)
                        shared_hits = len(a & b & winners)
                        a_hits, b_hits = len(a & winners), len(b & winners)
                        delta = a_hits-b_hits
                row = {'key': key, 'label': candidate['label'], 'size': size,
                    'cost': candidate['summary']['cost'], 'issue': issue, 'included': bool(included),
                    'status': 'settled' if included else 'pending' if draw is None and timing else 'excluded',
                    'overlap_count': len(a & b), 'swapped_count': len(a-b),
                    'candidate_hits': a_hits, 'uniform_hits': b_hits, 'shared_hits': shared_hits,
                    'rescued_winners': rescued, 'lost_winners': lost, 'hit_delta': delta,
                    'uniform_reference': uniform_interval(len(a-b)),
                    'source_sha256': candidate['source_sha256'], 'raw_file': candidate['raw_file'],
                    'reference_sha256': reference['source_sha256'], 'reference_file': reference['raw_file']}
                details.append(row)
                if included:
                    groups[key].append(row)
        periods.append({'issue': issue, 'rows': details})
    summaries = []
    for key, rows in groups.items():
        n = len(rows)
        summaries.append({'key': key, 'label': rows[0]['label'], 'size': rows[0]['size'],
            'periods': n, 'issues': [r['issue'] for r in rows],
            'wins': sum(r['hit_delta'] > 0 for r in rows), 'ties': sum(r['hit_delta'] == 0 for r in rows),
            'losses': sum(r['hit_delta'] < 0 for r in rows),
            'mean_hit_delta': sum(r['hit_delta'] for r in rows)/n,
            'rescued_winners': sum(len(r['rescued_winners']) for r in rows),
            'lost_winners': sum(len(r['lost_winners']) for r in rows)})
    payload = {'schema_version': 1, 'prospective_content_sha256': report['content_sha256'],
        'periods': periods, 'summaries': summaries, 'promotion_allowed': False, 'inference': None,
        'note': '只配对同一期、同号数、同成本且双方校验通过的原冻结池。共同号码不算换号收益；'
                '覆盖差＝换入命中−换出命中。95%范围按本期两池重叠计算均匀开奖的单期差值参照，'
                '不是未来命中区间，也不是多模型、多期或反复查看后的显著性检验。'
                '累计胜平负仅描述实际共同期；不据此换模型，号码池覆盖不能代替同注中十。'}
    return {**payload, 'content_sha256': digest(payload)}
