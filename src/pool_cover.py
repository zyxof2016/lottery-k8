"""Small candidate pools: predict membership, then cover that pool with few bets.

No function selecting a pool accepts the target draw. Uniform probabilities are
reference probabilities, never confidence in a model-ranked pool.
"""
from functools import lru_cache
from math import comb

from src.research.scoring import seeded_rng

POOL_SIZES = (20,25,30,35,40,50,60,70)
TARGETS = (10,15,18,20)


@lru_cache(maxsize=80)
def uniform_pool_reference(size):
    if type(size) is not int or not 1 <= size <= 80:
        raise ValueError('号码池大小须为1～80的整数')
    denominator=comb(80,20)
    pmf={h:comb(size,h)*comb(80-size,20-h)/denominator
         for h in range(max(0,20-(80-size)),min(20,size)+1)}
    return {'assumption':'均匀20/80开奖；不是模型的预测置信度',
            'expected_covered_winners':size/4,
            'targets':{str(t):sum(p for h,p in pmf.items() if h>=t) for t in TARGETS},
            'full_cover_probability':comb(size,20)/denominator if size>=20 else 0.}


def pool_orders(forecast, seed):
    model=list(forecast['variants']['fusion_adaptive']['fusion_ranking'])
    if len(model)!=80 or set(model)!=set(range(1,81)):
        raise ValueError('融合排名须完整覆盖1～80且不重复')
    # Share the already frozen efficiency baseline; never search seeds.
    uniform=(seeded_rng(seed,forecast['issue'],'efficiency_v1_uniform').permutation(80)+1).tolist()
    return {'model':model,'uniform':uniform}


def pool_plan(forecast, seed, size=30, basis='model'):
    from src.efficiency import partition_cover
    if type(size) is not int or size not in POOL_SIZES or basis not in ('model','uniform'):
        raise ValueError('围选池支持20、25、30、35、40、50、60、70球，依据须为model或uniform')
    order=pool_orders(forecast,seed)[basis]
    return {'tickets':partition_cover(order[:size]), 'basis':basis,
            'parent_strategy':'fusion_adaptive' if basis=='model' else None,
            'ranking':order, 'objective':'compact_pool_draw_recall',
            'pool_size':size, 'pool_numbers':sorted(order[:size]),
            'rationale':f'{size}球围选，以{(size+9)//10}注选十覆盖全部所选号码池；目标是用较小池尽可能包含20个开奖号，不能保证全部包含，也不保证单注中奖。'
                        +('按开奖前融合排名取号，未证明优于随机。' if basis=='model' else '同池大小均匀选号对照，无预测优势。')}


def review_pool(numbers, draw_numbers=None, ranking=None):
    pool=set(numbers)
    if not pool or len(pool)!=len(numbers) or any(type(n) is not int or not 1<=n<=80 for n in numbers):
        raise ValueError('无效号码池')
    draw=None if draw_numbers is None else set(draw_numbers)
    if draw is not None and (len(draw)!=20 or any(type(n) is not int or not 1<=n<=80 for n in draw)):
        raise ValueError('复盘须有20个不同的有效开奖号')
    if ranking is not None and (len(ranking)!=80 or set(ranking)!=set(range(1,81))):
        raise ValueError('无效完整排名')
    is_prefix=ranking is not None and pool==set(ranking[:len(pool)])
    needed=None
    if draw is not None and is_prefix:
        rank={n:i+1 for i,n in enumerate(ranking)}
        positions=sorted(rank[n] for n in draw)
        needed={str(t):positions[t-1] for t in TARGETS}
    hits=None if draw is None else len(pool&draw)
    return {'pool_size':len(pool),'pool_numbers':sorted(pool),
            'covered_winners':None if draw is None else sorted(pool&draw),
            'uncovered_winners':None if draw is None else sorted(draw-pool),
            'covered_winner_count':hits,'missed_count':None if hits is None else 20-hits,
            'draw_recall':None if hits is None else hits/20,
            'pool_precision':None if hits is None else hits/len(pool),
            'full_cover':None if hits is None else hits==20,
            'minimum_prefix_for_targets':needed,
            'prefix_benchmark_note':'开奖后沿当时冻结排名计算的最小前缀，是复盘指标；不是当时推荐，也不用于事后扩大号码池。',
            'uniform_reference':uniform_pool_reference(len(pool))}
