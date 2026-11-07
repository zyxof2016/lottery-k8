"""Actual issued budget tiers and set increments, without selecting past winners."""
from math import ceil

from src.coverage_budget import compare_coverage

TIERS = {20:'efficiency:model:2', 25:'efficiency:pool:model:25', 30:'efficiency:model:3',
         35:'efficiency:pool:model:35', 40:'efficiency:model:4', 50:'efficiency:model:5',
         60:'efficiency:pool:model:60', 70:'efficiency:pool:model:70'}
STEPS = ((20,30),(30,40),(40,50),(50,60),(60,70),(25,30),(35,40))


def capacity_audit(tickets):
    if not tickets or any(not 1<=len(t)<=10 or len(t)!=len(set(t)) or
                         any(type(n) is not int or not 1<=n<=80 for n in t) for t in tickets):
        raise ValueError('容量核对须使用有效实际票组')
    positions=sum(map(len,tickets)); union={n for t in tickets for n in t}
    bound=min(80,positions); pick=len(tickets[0]) if len({len(t) for t in tickets})==1 else None
    return {'bets':len(tickets),'number_positions':positions,'unique_numbers':len(union),
            'unique_capacity_bound':bound,'capacity_gap':bound-len(union),
            'attains_capacity':len(union)==bound,'repeated_positions':positions-len(union),
            'minimum_bets_for_same_union':ceil(len(union)/pick) if pick else None,
            'scope':'逐注位置的并集上界；扩大并集须增加池内不同号码，不是提高选号预测率，也不保证奖金增加。'}


def issued_budget_curve(strategies, draw_numbers=None):
    """Use only fixed tier names actually present in this original archive."""
    draw=None if draw_numbers is None else set(draw_numbers)
    if draw is not None and (len(draw)!=20 or any(type(n) is not int or not 1<=n<=80 for n in draw)):
        raise ValueError('预算复盘须有20个不同的有效开奖号')
    rows=[]; by_size={}
    for size,name in TIERS.items():
        if name not in strategies:continue
        detail=strategies[name];summary=detail['summary'];tickets=[t['numbers'] for t in detail['tickets']]
        union=sorted({n for t in tickets for n in t})
        if len(union)!=size or any(len(t)!=10 for t in tickets):
            raise ValueError('实际冻结档位与号码池或玩法不一致')
        row={'size':size,'name':name,'bets':len(tickets),'cost':summary['cost'],'numbers':union,
             'covered_winner_count':None if draw is None else len(set(union)&draw),
             'covered_winners':None if draw is None else sorted(set(union)&draw),
             'max_ticket_hits':None if draw is None else max(len(set(t)&draw) for t in tickets),
             'total_prize':None if draw is None else summary['total_prize'],
             'net_profit':None if draw is None else summary['net_profit'],
             'capacity':capacity_audit(tickets),'uniform_expected_hits':size/4}
        rows.append(row);by_size[size]=(row,tickets)
    if not rows:return None
    steps=[]
    for a,b in STEPS:
        if a not in by_size or b not in by_size:continue
        left,old=by_size[a];right,new=by_size[b]
        comparison=compare_coverage(old,new,draw_numbers)
        cost=right['cost']-left['cost']
        net=None if left['net_profit'] is None or right['net_profit'] is None else right['net_profit']-left['net_profit']
        prize=None if left['total_prize'] is None or right['total_prize'] is None else right['total_prize']-left['total_prize']
        steps.append({'from_size':a,'to_size':b,'from_name':left['name'],'to_name':right['name'],
            'cost_delta':cost,'net_delta':net,'prize_delta':prize,
            'hit_delta':comparison['covered_winner_delta'],
            'added_numbers':comparison['added_numbers'],'dropped_numbers':comparison['dropped_numbers'],
            'added_winners':comparison['extra_hit_numbers'],
            'dropped_winners':None if draw is None else sorted(set(comparison['dropped_numbers'])&draw),
            'preserves_original_union':comparison['preserves_original_union'],
            'same_cost_more_numbers':cost==0 and comparison['original_coverage']<comparison['proposed_coverage']
                                     and comparison['preserves_original_union'],
            'extra_hit_per_extra_yuan':None if cost<=0 or draw is None else comparison['covered_winner_delta']/cost})
    return {'rows':rows,'steps':steps,'actual_recommendations_only':True,
            'selection_rule':'固定展示实际发布的档位，比较仅由成本与集合关系定义，不按已开奖奖金或命中挑冠军。'}


def aggregate_budget_steps(rows):
    result=[]
    for a,b in STEPS:
        pairs=[]
        for row in rows:
            if not row['eligible_for_aggregate']:continue
            for step in (row.get('budget_curve') or {}).get('steps',[]):
                if (step['from_size'],step['to_size'])==(a,b):
                    pairs.append({'issue':row['issue'],**step})
        n=len(pairs);complete=[p for p in pairs if p['net_delta'] is not None]
        result.append({'from_size':a,'to_size':b,'periods':n,'issues':[p['issue'] for p in pairs],
            'mean_hit_delta':sum(p['hit_delta'] for p in pairs)/n if n else None,
            'total_cost_delta':sum(p['cost_delta'] for p in pairs) if n else None,
            'complete_net_delta':sum(p['net_delta'] for p in complete) if complete else None,
            'prize_complete_pairs':len(complete),
            'preserves_original_union_all':all(p['preserves_original_union'] for p in pairs) if n else None,
            'same_cost_more_numbers_all':all(p['same_cost_more_numbers'] for p in pairs) if n else None,
            'rows':pairs})
    return result
