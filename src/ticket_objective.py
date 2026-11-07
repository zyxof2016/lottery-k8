"""Fixed allocations of the same ranked 40-ball pool; no draw-label input."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import comb, fsum, prod

from src.efficiency import partition_cover
from src.prizes import fixed_table

METHODS = ('snake', 'rank_blocks', 'round_robin', 'top_heavy')
POLICY = {'version': 1, 'methods': list(METHODS), 'baseline': 'snake',
    'pool_size': 40, 'bets': 4, 'pick_n': 10, 'cost': 8,
    'primary_metric': 'at_least5', 'minimum_effect': .02,
    'description': 'Fixed-pool allocation experiment, not a number-prediction change.',
    'promotion_requires_prospective_confirmation': True}


def allocate(ranked_pool, method):
    pool = list(ranked_pool)
    if (len(pool) != 40 or len(set(pool)) != 40
            or any(type(n) is not int or not 1 <= n <= 80 for n in pool)):
        raise ValueError('须提供40个不同且已排序的1～80号码')
    if method == 'snake':
        tickets = partition_cover(pool)
    elif method == 'rank_blocks':
        tickets = [sorted(pool[i:i+10]) for i in range(0,40,10)]
    elif method == 'round_robin':
        tickets = [sorted(pool[i::4]) for i in range(4)]
    elif method == 'top_heavy':
        tickets = [sorted(pool[:10]), *partition_cover(pool[10:])]
    else:
        raise ValueError('未知构票试验规则')
    assert len(tickets) == 4 and all(len(t) == 10 for t in tickets)
    assert Counter(n for t in tickets for n in t) == Counter(pool)
    return tickets


def observations(tickets, draw, issue):
    hits = [len(set(t)&set(draw)) for t in tickets]
    table = fixed_table(issue)[10]
    prizes = [table.get(h,0.) for h in hits]
    positive = max(hits) >= 5
    any_prize = positive or 0 in hits
    return {'at_least5': float(positive), 'at_least6': float(max(hits)>=6),
        'any_prize': float(any_prize), 'zero_only_prize': float(any_prize and not positive),
        'fixed_prize': fsum(prizes), 'fixed_net': fsum(prizes)-8.,
        'max_hits': float(max(hits)), 'covered_winners': len({n for t in tickets for n in t}&set(draw)),
        'ticket_hits': hits, 'floating_top_tickets': hits.count(10)}


@lru_cache(maxsize=2)
def exact_uniform_reference(legacy=False):
    """Exact joint hypergeometric null for four disjoint pick-ten tickets."""
    denominator = comb(80,20)
    table = fixed_table('2025349' if legacy else '2025350')[10]
    masses=[];terms={k:[] for k in ('at_least5','at_least6','any_prize','zero_only_prize','fixed_prize','max_hits')}
    for hits in product(range(11),repeat=4):
        h=sum(hits)
        if h>20:
            continue
        mass=prod(comb(10,n) for n in hits)*comb(40,20-h)/denominator
        positive=max(hits)>=5;won=positive or 0 in hits
        values={'at_least5':positive,'at_least6':max(hits)>=6,'any_prize':won,
            'zero_only_prize':won and not positive,'fixed_prize':fsum(table.get(n,0.) for n in hits),'max_hits':max(hits)}
        masses.append(mass)
        for key in terms:terms[key].append(mass*values[key])
    assert abs(fsum(masses)-1)<1e-12
    return {key:fsum(v) for key,v in terms.items()} | {'covered_winners':10.,
        'method':'exact_joint_hypergeometric_four_disjoint_pick10', 'bets':4,'cost':8}
