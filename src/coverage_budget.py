"""Set-based coverage efficiency, independent of unknown winning numbers."""
from math import ceil


def compare_coverage(original, proposed, draw_numbers=None):
    if not original or not proposed:
        raise ValueError('覆盖对照须有原票组及新票组')
    for ticket in [*original,*proposed]:
        if not 1<=len(ticket)<=10 or len(ticket)!=len(set(ticket)) or any(type(n) is not int or not 1<=n<=80 for n in ticket):
            raise ValueError('覆盖对照票组无效')
    old={n for t in original for n in t};new={n for t in proposed for n in t}
    draw=None if draw_numbers is None else set(draw_numbers)
    if draw is not None and (len(draw)!=20 or any(type(n) is not int or not 1<=n<=80 for n in draw)):
        raise ValueError('复盘须有20个不同的有效开奖号')
    preserved=old<=new
    return {'original_bets':len(original),'proposed_bets':len(proposed),
        'original_cost':2.*len(original),'proposed_cost':2.*len(proposed),
        'saved_bets':len(original)-len(proposed),'saved_cost':2.*(len(original)-len(proposed)),
        'original_coverage':len(old),'proposed_coverage':len(new),
        'retained_numbers':sorted(old&new),'added_numbers':sorted(new-old),'dropped_numbers':sorted(old-new),
        'same_union':old==new,'preserves_original_union':preserved,
        'no_lower_unique_hits_for_any_draw':preserved,
        'fewer_bets_and_no_loss':len(proposed)<len(original) and preserved,
        'fewer_bets_and_more_numbers':len(proposed)<len(original) and old<new,
        'new_repeated_positions':sum(map(len,proposed))-len(new),
        'new_unique_capacity':min(80,sum(map(len,proposed))),
        'attains_unique_capacity':len(new)==min(80,sum(map(len,proposed))),
        'original_covered_winners':None if draw is None else len(old&draw),
        'proposed_covered_winners':None if draw is None else len(new&draw),
        'covered_winner_delta':None if draw is None else len(new&draw)-len(old&draw),
        'extra_hit_numbers':None if draw is None else sorted((new-old)&draw),
        'note':'保留原并集可保证不同开奖号覆盖不减少，但不保证新增号码会开出，也不保证逐注奖金、中奖率或净收益不下降。'}


def coverage_plan(forecast, goal='expand', bets=4):
    from src.efficiency import partition_cover
    base=forecast['variants']['fusion_adaptive'];ranking=base['fusion_ranking']
    if len(ranking)!=80 or set(ranking)!=set(range(1,81)):
        raise ValueError('缺少有效的冻结融合排名')
    original=base['tickets'];union={n for t in original for n in t}
    if any(len(t)!=10 for t in original):
        raise ValueError('覆盖效率入口使用选十原票组')
    minimum=ceil(len(union)/10)
    if goal not in ('preserve','expand') or type(bets) is not int or not 1<=bets<=7:
        raise ValueError('覆盖目标须为preserve或expand，预算须为1～7注')
    if minimum>7:
        raise ValueError(f'原并集有{len(union)}号，至少需{minimum}注；不能在最多7注内保留全部原号')
    if bets<minimum:
        raise ValueError(f'保留原{len(union)}号至少需要{minimum}注；减少到{bets}注必须丢号，请提高注数或另选缩池方案')
    # Preserve every original number before filling unused positions by frozen rank.
    order=[n for n in ranking if n in union]+[n for n in ranking if n not in union]
    size=len(union) if goal=='preserve' else bets*10
    tickets=partition_cover(order[:size]);comparison=compare_coverage(original,tickets)
    return {'tickets':tickets,'ranking':ranking,'selection_order':order,
        'pool_numbers':sorted(order[:size]),'pool_size':size,'goal':goal,
        'baseline_tickets':original,'original_union':sorted(union),'minimum_preserving_bets':minimum,
        'coverage_comparison':comparison,
        'rationale':(f'保留原融合{len(original)}注的全部{len(union)}号，'
                     + (f'压缩为最少{len(tickets)}注选十' if goal=='preserve' else f'用{len(tickets)}注选十覆盖{size}号，新增{size-len(union)}号')
                     + '；不同开奖号覆盖不会因丢失原号而下降，新增号可能不中奖，逐注奖金可能改变。')}


def issued_coverage_options(strategies, draw_numbers=None):
    """Pre-draw set dominance among actual issued strategies, never outcome ranking."""
    if 'fusion_adaptive' not in strategies:
        return None
    baseline=strategies['fusion_adaptive'];original=[t['numbers'] for t in baseline['tickets']]
    rows=[];seen=set()
    for name,detail in strategies.items():
        tickets=[t['numbers'] for t in detail['tickets']]
        if len(tickets)>=len(original):
            continue
        comparison=compare_coverage(original,tickets,draw_numbers)
        identity=tuple(sorted(tuple(sorted(t)) for t in tickets))
        if not comparison['fewer_bets_and_no_loss'] or identity in seen:
            continue
        seen.add(identity);rows.append({'name':name,**comparison,
            'total_prize':detail['summary']['total_prize'],'net_profit':detail['summary']['net_profit']})
    frontier=[]
    for row in rows:
        union=set(row['retained_numbers'])|set(row['added_numbers'])
        if not any(other['proposed_bets']<=row['proposed_bets'] and
                   union <= (set(other['retained_numbers'])|set(other['added_numbers'])) and
                   (other['proposed_bets']<row['proposed_bets'] or other['proposed_coverage']>row['proposed_coverage'])
                   for other in rows):frontier.append(row)
    return {'baseline':{'name':'fusion_adaptive',**baseline['summary']},
            'options':sorted(frontier,key=lambda r:(r['proposed_bets'],-r['proposed_coverage'],r['name'])),
            'selection_rule':'仅按注数及实际号码集合的包含关系筛选，不按已知命中数或奖金选历史冠军。',
            'actual_recommendations_only':True}
