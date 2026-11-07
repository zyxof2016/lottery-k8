"""Read-only explanations from frozen evidence and actual bets, never a reforecast."""
from collections import Counter
from itertools import combinations
from math import fsum, isfinite

EXPERTS=('hot_number','cold_number','omission','follow_last','avoid_last_hot','odd_even_balance','zone_rotation')
LABELS=dict(zip(EXPERTS,('热号','冷号','遗漏','跟随上期','避开上期热号','奇偶偏好','分区轮动')))
VERSION=1


def _ranking(value):
    return list(value) if isinstance(value,list) and len(value)==80 and all(type(n) is int for n in value) and set(value)==set(range(1,81)) else None


def _scores(raw, weights, ranking):
    if not raw or weights is None:
        return None,None
    if not isinstance(weights,dict):
        weights=dict(zip(EXPERTS,weights))
    if (set(weights)!=set(EXPERTS) or any(not isfinite(float(w)) or w<0 for w in weights.values())
            or abs(fsum(weights.values())-1)>1e-10):
        raise ValueError('冻结专家权重无效')
    if any(e not in raw or len(raw[e])!=80 or any(not isfinite(float(v)) for v in raw[e]) for e in EXPERTS):
        raise ValueError('冻结专家评分不完整或非有限数值')
    # Use the original dot-product convention; the frozen order stays authoritative.
    import numpy as np
    fused=(np.asarray([weights[e] for e in EXPERTS])@np.asarray([raw[e] for e in EXPERTS])).tolist()
    if ranking and any(fused[a-1]+1e-12<fused[b-1] for a,b in zip(ranking,ranking[1:])):
        raise ValueError('冻结排名与评分权重不一致')
    return fused,weights


def _rounds(plan, tickets, fused):
    """Audit each archived bet against its own pre-bet exposure; no new bet is issued."""
    if fused is None or not plan or len(tickets)>80:
        return {},None
    pool=plan['candidate_pool'];alpha=plan['evidence_weight'];exposure=Counter();seen=set()
    decisions={n:[] for n in pool};verified=True
    for i,ticket in enumerate(tickets,1):
        count=len(ticket)
        values={n:alpha*fused[n-1]+(1-alpha)/(1+exposure[n]) for n in pool}
        order=sorted(pool,key=lambda n:(-values[n],pool.index(n)))
        leading=tuple(sorted(order[:count]));actual=tuple(sorted(ticket))
        fallback=leading in seen
        expected=next(tuple(sorted(c)) for c in combinations(order,count) if tuple(sorted(c)) not in seen) if fallback else leading
        valid=actual==expected
        verified &= valid
        positions={n:j+1 for j,n in enumerate(order)}
        for n in pool:
            decisions[n].append({'ticket':i,'selected':n in ticket,'exposure_before':exposure[n],
                'objective_score':values[n],'objective_rank':positions[n],
                'cutoff_score':values[order[count-1]],'pick_n':count,
                'duplicate_fallback':fallback,'rule_verified':valid})
        seen.add(actual);exposure.update(actual)
    return decisions,verified


def explain_numbers(payload, strategy, ticket_rows, draw_numbers=None):
    """Always return 80 factual rows; absent evidence remains absent.

    For structural daily plans the archived adaptive fusion is a labelled
    reference. Uniform selection is explained from its own stored ordering.
    """
    tickets=[t['numbers'] for t in ticket_rows]
    exposure=Counter(n for t in tickets for n in t);union=set(exposure)
    draw=None if draw_numbers is None else set(draw_numbers)
    model=None;forecast={};plan={};kind='unknown';reference_only=False;raw=None;weights=None
    ranking=None;selection_order=None;core=set();rescue=set();removed=set();origins={}
    original_union=set()
    pool=set(union);greedy=None;label='未保存融合模型证据';top_k=None
    if payload and payload.get('kind')=='daily':
        forecast=payload['forecast'];variants=forecast['variants']
        if strategy in variants:
            model=strategy;greedy=variants[strategy];plan=greedy;kind='greedy'
            core=set(plan['core']);rescue=set(plan['rescue']);removed=set(plan['removed_from_fusion'])
            pool=set(plan['candidate_pool']);origins=plan['rescue_sources'];top_k=len(plan['fusion_top_k'])
        elif strategy in payload.get('efficiency',{}):
            plan=payload['efficiency'][strategy];model=plan.get('parent_strategy')
            selection_order=_ranking(plan.get('ranking'))
            kind='same_union' if plan.get('basis')=='same_union' else 'rank_prefix' if model else 'uniform'
        else:
            plan=payload.get('presets',{}).get(strategy,{});kind='structural'
        reference_only=kind not in ('greedy','rank_prefix')
        model=model or 'fusion_adaptive';score_plan=variants[model]
        ranking=_ranking(score_plan.get('fusion_ranking'));raw=forecast.get('expert_scores');weights=score_plan.get('weights')
        label=model
    elif payload and payload.get('kind')=='interactive':
        plan=payload['plan'];meta=plan.get('pool_metadata',{})
        selection_order=_ranking(meta.get('ranking'))
        if meta.get('basis')=='model':
            ranking=selection_order;label='fusion_adaptive'
            if meta.get('objective')=='coverage_efficiency':
                kind='coverage';selection_order=_ranking(meta.get('selection_order'))
                original_union=set(meta.get('original_union',[]))
                if selection_order is None or pool!=set(selection_order[:len(pool)]) or not original_union<=pool:
                    raise ValueError('保留原并集的覆盖票组与冻结取号顺序不一致')
            else:kind='rank_prefix'
            evidence=plan.get('pool_evidence')
            if evidence and len(evidence)==80:
                raw={e:[r['expert_scores'][e] for r in evidence] for e in EXPERTS}
            weights=meta.get('expert_weights')
        else:
            kind='uniform' if meta.get('basis')=='uniform' else 'structural'
    if kind=='rank_prefix':
        selection_order=selection_order or ranking
        if selection_order is None or pool!=set(selection_order[:len(pool)]):
            raise ValueError('冻结排名前缀与实际围选池不一致')
    fused,weights=_scores(raw,weights,ranking)
    rank={n:i+1 for i,n in enumerate(ranking or [])}
    selection_rank={n:i+1 for i,n in enumerate(selection_order or [])}
    rounds,rounds_verified=_rounds(greedy,tickets,fused)
    tie_counts=Counter(fused or [])
    policies={
        'greedy':f"候选池{len(pool)}号，核心{len(core)}号、救援{len(rescue)}号；每注按α×融合分+(1−α)/(1+此前出现次数)排序，α={greedy['evidence_weight'] if greedy else 0:g}；同分按候选池顺序，重复整注时顺次去重组合。",
        'rank_prefix':f'选取冻结排名前{len(pool)}号，再按归档的分配/轮转规则组票；池大小已预先确定，开奖后不扩池。',
        'coverage':f'优先保留原融合并集的全部{len(original_union)}号，剩余位置按冻结融合排名补足至{len(pool)}号；以最少选十注数覆盖，不丢原号、不按开奖号取号。',
        'same_union':'只保留原融合票组的号码并集，以最少同玩法注数重组；不会增加原并集以外的号码。',
        'uniform':'按冻结种子与期号确定性均匀取号/轮转构票，融合评分不参与该方案选号。',
        'structural':'按原档案的确定性守号、分散、复式或胆拖规则构票，未使用融合分数筛选；以原始票组为准。',
        'unknown':'旧保存记录只有实际号码，没有当时模型评分、门槛及筛选过程，无法恢复具体选择理由。'}
    if kind=='structural' and payload and payload.get('kind')!='daily':
        policies[kind]='本档案未保存融合筛选证据，仅按原始结构票组核对实际号码，不推断当时是否使用外部模型。'
    window=(payload.get('settings',{}).get('research',{}).get('feature_window')
            if payload and payload.get('kind')=='daily' else plan.get('pool_metadata',{}).get('config',{}).get('feature_window'))
    expert_rules=dict(zip(EXPERTS,(
        '按冻结窗口内出现频次排序，频次越高评分越高。',
        '按冻结窗口内出现频次反向排序；与热号评分互补，不能算独立预测证据。',
        '按距最近出现的期数排序，遗漏越久评分越高。',
        '按是否出现在上期排序；只体现跟随上期的规则。',
        '将上期已出号码的原始分设为−1，其余按窗口频次排序。',
        '优先窗口总频次较少的奇/偶一侧，再按频次排序；另一侧原始分为−1。',
        '优先窗口频次最低的20号分区（并列最低可多区），其余区原始分为−1。')))
    rows=[]
    for n in range(1,81):
        r=rank.get(n);included=exposure[n]>0
        if kind=='greedy':
            if n in core:gate=f'融合第{r}/80名，进入前{len(core)}名核心池'
            elif n in rescue:
                source=origins.get(str(n),[])
                names='、'.join('均匀随机救援' if x=='uniform_random' else LABELS.get(x,x)+'自身Top-K' for x in source)
                gate=f'未进前{len(core)}名核心池，经{names or "冻结救援名单"}入池'
            elif n in removed:gate=f'原融合Top-{top_k}第{r}名；预留{len(rescue)}个救援位置后未进前{len(core)}核心，也未获救援'
            else:gate=f'融合第{r}/80名，未进前{len(core)}名核心池，且未获救援'
        elif kind=='rank_prefix':
            position=selection_rank[n]
            gate=f'冻结融合排名第{position}/80名，'+(f'位于前{len(pool)}名门槛内，入选围选池' if n in pool else f'超过前{len(pool)}名门槛，未入围选池')
        elif kind=='coverage':
            gate='属于原融合票组并集，优先全部保留' if n in original_union else f'原并集以外，按冻结融合第{r}名补入剩余票位' if n in pool else f'原并集以外，冻结融合第{r}名未进入剩余补位范围'
        elif kind=='same_union':gate='在原融合票组号码并集中，保持同覆盖保留' if n in pool else '不在原融合票组号码并集中；同覆盖减注不额外加号'
        elif kind=='uniform':
            if selection_order and pool==set(selection_order[:len(pool)]):
                gate=f'冻结均匀序列第{selection_rank[n]}位，'+(f'位于前{len(pool)}位取号范围' if n in pool else f'超出前{len(pool)}位取号范围')
            else:gate='确定性均匀构票选入；未用融合排名' if included else '确定性均匀构票未选入；档案未保存完整取号序列，不推断具体序位'
        elif kind=='structural':
            recorded_daily=payload and payload.get('kind')=='daily'
            gate=('原结构规则实际选入，未用融合分数筛选' if included else '原结构规则未选入，未用融合分数筛选') if recorded_daily else ('原始结构票组实际选入；未保存融合筛选依据' if included else '原始结构票组未选入；未保存融合筛选依据')
        else:gate='只有旧票组记录；当时筛选依据未保存'
        indices=[i for i,t in enumerate(tickets,1) if n in t]
        outcome=f'实际分配到第{"、".join(map(str,indices[:20]))}注'+(f'等{len(indices)}注' if len(indices)>20 else f'，共{len(indices)}次') if included else '实际未进入任何一注'
        if kind=='greedy' and n in pool and not included:
            outcome+='；虽已入池，但有限注数下的证据/分散构票目标未分配票位'
        reason=gate+'；'+outcome+'。'
        if fused is not None and kind in ('greedy','rank_prefix','same_union','coverage'):
            reason=f'冻结融合分{fused[n-1]:.6f}；'+reason
        if kind=='greedy' and rounds_verified is False:
            reason+='逐注规则未能完整校验，不据此推断某一得分门槛。'
        contributions={e:float(weights[e]*raw[e][n-1]) for e in EXPERTS} if weights else None
        rows.append({'number':n,'fusion_rank':r,'fusion_score':None if fused is None else fused[n-1],
            'weighted_contributions':contributions,'expert_scores':{e:raw[e][n-1] for e in EXPERTS} if raw else None,
            'score_tie_count':None if fused is None else tie_counts[fused[n-1]],
            'selection_order_rank':selection_rank.get(n),'selected':included,'in_candidate_pool':None if kind=='unknown' else n in pool,
            'in_core':n in core,'rescued':n in rescue,'rescue_sources':origins.get(str(n),[]),
            'ticket_exposure':exposure[n],'ticket_indices':indices,'gate_reason':gate,'selection_reason':reason,
            'construction_decisions':rounds.get(n,[]),'draw_hit':None if draw is None else n in draw})
    buckets=[]
    for start in range(0,80,10):
        numbers=(ranking or [])[start:start+10]
        buckets.append({'first_rank':start+1,'last_rank':start+len(numbers),'numbers':numbers,
            'draw_hits':None if draw is None or not ranking else len(set(numbers)&draw),
            'selected':sum(exposure[n]>0 for n in numbers)})
    missed=[] if draw is None else [x for x in rows if x['draw_hit'] and not x['selected']]
    return {'version':VERSION,'available':ranking is not None,
        'evidence_status':'weighted_scores_and_frozen_ranking' if fused is not None else 'frozen_ranking_only' if ranking else 'unavailable',
        'model':label,'reference_only':reference_only,'selector_uses_fusion':kind in ('greedy','rank_prefix','coverage'),
        'expert_weights':weights,'expert_rules':expert_rules,'feature_window':window,
        'selection_kind':kind,'policy_text':policies[kind],
        'candidate_count':None if kind=='unknown' else len(pool),'core_count':len(core),'rescue_count':len(rescue),
        'construction_verified':rounds_verified,'ranking':ranking,'ranked_numbers':sorted(rows,key=lambda x:x['fusion_rank'] or x['number']),
        'rank_buckets':buckets,'missed_winners':missed,
        'missing_evidence_note':'原始评分和完整排名已保存，但当时融合权重未保存，不能补造准确融合分数及专家贡献。' if ranking and fused is None else None,
        'derivation_note':'排名与票组沿用原始档案；融合分数和解释仅从冻结评分、权重及票组读取/核算，不重新训练、选号或改写原档案。评分不是中奖概率，选择理由不能解释随机开奖。'}
