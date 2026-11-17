"""Outcome-free pool combinations; no historical champion or post-draw fitting."""
from collections import Counter, deque
from functools import lru_cache
from math import ceil

import numpy as np
from scipy.stats import t as student_t

from src.research.scoring import seeded_rng

SIZES = (10,15,20,25,30,35,40,50,60,70)
FAMILIES = ('experts','fusion_family','all_schemes','distinct_schemes')
FRACTIONS = (1.,.75,.5,.25,0.) # 0 denotes union, never all 80 zero-vote numbers.
METHODS = ('fusion','experts_frequency','experts_fusion_tie','fusion_family_frequency',
           'all_schemes_frequency','distinct_schemes_frequency','stratified')
POLICY = {'version':1,'sizes':list(SIZES),'families':list(FAMILIES),'fractions':list(FRACTIONS),
    'selector_window':120,'selector_minimum_periods':120,'selector_refit':20,
    'selector_minimum_effect':.2,'selector_family_alpha':.05,
    'frequency_ties':'number_ascending; experts_fusion_tie separately uses frozen fusion rank',
    'zero_vote_fill':'固定大小高频池不足K号时，按各自固定破同分顺序补0票号；阈值交集不补号。',
    'mode':'retrospective_exploratory','default_replacement_allowed':False}


def normalize_pools(pools):
    result=[]
    for pool in pools:
        values=list(pool)
        if any(type(n) is not int or not 1<=n<=80 for n in values):raise ValueError('号码须为1～80整数')
        result.append(tuple(sorted(set(values))))
    if not result:raise ValueError('至少需要一个号码池')
    return result


def pool_families(named):
    if not named:raise ValueError('缺少实际推荐池')
    values=normalize_pools(list(named.values()))
    singles=[named[n] for n in named if n.startswith('single:')]
    fused=[named[n] for n in ('fusion_adaptive','fusion_equal','weight_perturbed') if n in named]
    return {'experts':normalize_pools(singles),'fusion_family':normalize_pools(fused),
        'all_schemes':values,'distinct_schemes':list(dict.fromkeys(values))}


def votes(pools):return Counter(n for pool in normalize_pools(pools) for n in pool)


def frequency_ranking(pools, fusion_ranking, *, fusion_tie=False):
    if len(fusion_ranking)!=80 or set(fusion_ranking)!=set(range(1,81)):raise ValueError('冻结排名无效')
    counts=votes(pools);rank={n:i for i,n in enumerate(fusion_ranking)}
    return sorted(range(1,81),key=lambda n:(-counts[n],rank[n] if fusion_tie else n))


def threshold_pool(pools, fraction):
    values=normalize_pools(pools)
    if fraction not in FRACTIONS:raise ValueError('未知固定交叉门槛')
    cutoff=max(1,ceil(fraction*len(values)))
    return sorted(n for n,count in votes(values).items() if count>=cutoff)


def combination_rankings(named, fusion_ranking, seed, issue):
    groups=pool_families(named)
    result={'fusion':list(fusion_ranking)}
    for family in FAMILIES:result[family+'_frequency']=frequency_ranking(groups[family],fusion_ranking)
    result['experts_fusion_tie']=frequency_ranking(groups['experts'],fusion_ranking,fusion_tie=True)
    # Interleave independent fixed permutations of the four 20-rank strata.
    rng=seeded_rng(seed,issue,'cross_pool_strata_v1')
    strata=[rng.permutation(fusion_ranking[i:i+20]).tolist() for i in range(0,80,20)]
    result['stratified']=[group[i] for i in range(20) for group in strata]
    return result,groups


@lru_cache(maxsize=16)
def _fixed_presets(seed):
    from src.recommendations import presets
    return {name:tuple(sorted({n for ticket in plan['tickets'] for n in ticket}))
            for name,plan in presets('2020001',seed,'fixed').items()}


def forecast_pools(forecast,seed):
    from src.efficiency import efficiency_plans
    result={name:tuple(plan['final_union']) for name,plan in forecast['variants'].items()}
    result.update(_fixed_presets(seed))
    result.update({name:tuple(sorted({n for t in p['tickets'] for n in t}))
                   for name,p in efficiency_plans(forecast,seed,4).items()})
    return result


class GuardedSelector:
    """Choose a predeclared rule using earlier issued predictions' labels only."""
    def __init__(self):
        self.history=deque(maxlen=POLICY['selector_window']);self.selection={k:'fusion' for k in SIZES}
        self.cutoff=None;self.refit_issue=None

    def choose(self,issue):
        if self.history and self.history[-1][0]>=issue:raise ValueError('选择器存在前视数据')
        if len(self.history)>=POLICY['selector_minimum_periods'] and (self.refit_issue is None or
                int(self.history[-1][2])%POLICY['selector_refit']==0):
            rows=np.asarray([r[1] for r in self.history]);n=len(rows);width=20
            groups=np.array_split(np.arange(n),n//width)
            critical=student_t.ppf(1-POLICY['selector_family_alpha']/(2*(len(METHODS)-1)),len(groups)-1)
            for j,k in enumerate(SIZES):
                self.selection[k]='fusion';best=-float('inf')
                for i,method in enumerate(METHODS[1:],1):
                    difference=rows[:,i,j]-rows[:,0,j]
                    lift=rows[:,i,j]-k/4
                    def lower(values):
                        blocks=np.asarray([values[g].mean() for g in groups])
                        se=((blocks.var(ddof=1)+.25**2)/len(blocks))**.5
                        return values.mean()-critical*se
                    if (difference.mean()>=POLICY['selector_minimum_effect'] and lower(difference)>0
                            and lower(lift)>0 and difference.mean()>best):
                        self.selection[k]=method;best=float(difference.mean())
            self.cutoff=self.history[-1][0];self.refit_issue=issue
        return dict(self.selection),{'training_cutoff':self.cutoff,'refit_issue':self.refit_issue,
            'training_periods':len(self.history),'minimum_periods':POLICY['selector_minimum_periods']}

    def observe(self,issue,hits):
        values=np.asarray(hits,float)
        if values.shape!=(len(METHODS),len(SIZES)) or not np.isfinite(values).all() or (values<0).any() or (values>20).any():
            raise ValueError('选择器标签形状或命中数无效')
        if self.history and issue<=self.history[-1][0]:raise ValueError('训练期号必须递增')
        serial=1 if not self.history else self.history[-1][2]+1
        self.history.append((issue,values.copy(),serial))


def empirical_frontier(rows):
    """Descriptive mean-size/mean-recall frontier, never a forecast guarantee."""
    return [name for name,row in rows.items() if not any(
        other['pool_size']<=row['pool_size'] and other['covered_winners']>=row['covered_winners'] and
        (other['pool_size']<row['pool_size'] or other['covered_winners']>row['covered_winners'])
        for candidate,other in rows.items() if candidate!=name)]


def actual_pool_review(strategies,fusion_ranking,seed,issue,draw_numbers=None):
    """New combinations of actual archived inputs, explicitly not past publications."""
    named={name:sorted({n for t in value['tickets'] for n in t['numbers']}) for name,value in strategies.items()}
    if not all(n in named for n in ('fusion_adaptive','fusion_equal','weight_perturbed')) or not any(n.startswith('single:') for n in named):
        return None
    orders,groups=combination_rankings(named,fusion_ranking,seed,issue)
    draw=None if draw_numbers is None else set(draw_numbers)
    if draw is not None and (len(draw)!=20 or any(type(n) is not int or not 1<=n<=80 for n in draw)):
        raise ValueError('开奖号须为20个不同的有效号码')
    original=set(named['fusion_adaptive']);rows=[]
    from src.rank_coverage import coverage
    ranking_rows=[]
    for method in METHODS:
        order=list(orders[method])
        item={'method':method,'ranking':order}
        if draw is not None:
            ranks,need=coverage(order,draw)
            item['winning_ranks']=ranks
            item['need']=need
        ranking_rows.append(item)
    definitions=[(f'{method}:{k}',method,k,orders[method][:k]) for k in (20,30,40,50,60,70) for method in METHODS]
    definitions +=[(f'{family}:threshold:{fraction:g}',family,None,threshold_pool(groups[family],fraction))
                  for family in FAMILIES for fraction in FRACTIONS]
    for name,method,limit,pool in definitions:
        selected=set(pool)
        rows.append({'name':name,'method':method,'limit':limit,'pool_size':len(selected),'pool_numbers':sorted(selected),
            'minimum_pick10_bets':ceil(len(selected)/10) if len(selected)>=10 else None,
            'covered_winner_count':None if draw is None else len(selected&draw),
            'covered_winners':None if draw is None else sorted(selected&draw),
            'uncovered_winners':None if draw is None else sorted(draw-selected),
            'dropped_original_numbers':sorted(original-selected),
            'dropped_original_winners':None if draw is None else sorted((original-selected)&draw),
            'uniform_expected_hits':len(selected)/4,'over_70_reference_only':len(selected)>70})
    return {'basis':'derived_from_actual_archived_pools','actual_recommendation':False,'source_pool_count':len(named),
        'family_counts':{name:len(pools) for name,pools in groups.items()},'strategies':rows,'rankings':ranking_rows,
        'note':'原号码池是实际冻结输入；此交叉规则为现在推导的诊断，不是当时已发布的组合，不纳入实际推荐成绩。只按所选集合计算，开奖标签不参与取号。'}
