"""Fixed cross-pool grid, causal selection and separate chronological holdout."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.cross_pool import (FAMILIES,FRACTIONS,METHODS,POLICY,SIZES,GuardedSelector,
    combination_rankings,empirical_frontier,forecast_pools,threshold_pool)
from src.fetcher import load_from_csv
from src.pool_cover import pool_orders,uniform_pool_reference
from src.research.audit import history_digest,source_snapshot,write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.statistics import adjust_pvalues,inference

ALL_METHODS=(*METHODS,'uniform','causal_selector')


def threshold_name(family,fraction):return f'{family}:threshold:{fraction:g}'


def registry():
    return [f'{method}:{k}' for k in SIZES for method in ALL_METHODS]+[
        threshold_name(f,t) for f in FAMILIES for t in FRACTIONS]


def observations(pool,draw,uniform,fusion,original):
    selected=set(pool);size=len(selected);hits=len(selected&draw)
    return [size,hits,len(set(uniform[:size])&draw),len(set(fusion[:size])&draw),
            int(hits==20),int(hits>=15),int(hits>=18),len((original-selected)&draw)]


def summarize(values):
    a=np.asarray(values,float);sizes=a[:,0];hits=a[:,1];nonempty=sizes>0
    return {'pool_size':float(sizes.mean()),'covered_winners':float(hits.mean()),
        'draw_recall':float(hits.mean()/20),'pooled_precision':float(hits.sum()/sizes.sum()) if sizes.sum() else None,
        'matched_uniform_hits':float(a[:,2].mean()),'matched_fusion_hits':float(a[:,3].mean()),
        'coverage_lift':float((hits-sizes/4).mean()),'full_cover_rate':float(a[:,4].mean()),
        'full_cover_count':int(a[:,4].sum()),'at_least15':float(a[:,5].mean()),'at_least18':float(a[:,6].mean()),
        'dropped_original_winners':float(a[:,7].mean()),'empty_rate':float((~nonempty).mean()),
        'min_size':int(sizes.min()),'max_size':int(sizes.max()),'periods':len(a)}


def evaluate(records,config,trace_path=None):
    names=registry();series={name:[] for name in names};selector=GuardedSelector();issues=[];choices={k:{} for k in SIZES}
    by_issue={r.issue:r for r in records};keys=[]
    for name in names:
        if name.startswith('uniform:'):continue
        keys.append(name+'/minus_uniform')
        if not name.startswith('fusion:'):keys.append(name+'/minus_fusion_same_size')
    differences=[];source_counts=[]
    trace=gzip.open(trace_path,'xt',encoding='utf-8') if trace_path else None
    try:
        for forecast in rolling_forecasts(records,config):
            issue=forecast['issue'];cutoff=forecast['data_cutoff']
            if cutoff>=issue:raise ValueError('交叉方案评估存在前视数据')
            named=forecast_pools(forecast,config.seed);orders,groups=combination_rankings(named,
                forecast['variants']['fusion_adaptive']['fusion_ranking'],config.seed,issue)
            orders['uniform']=pool_orders(forecast,config.seed)['uniform']
            chosen,selection=selector.choose(issue)
            pools={f'{method}:{k}':orders[chosen[k] if method=='causal_selector' else method][:k]
                   for k in SIZES for method in ALL_METHODS}
            pools.update({threshold_name(f,t):threshold_pool(groups[f],t) for f in FAMILIES for t in FRACTIONS})
            draw=by_issue[issue].numbers;original=set(forecast['variants']['fusion_adaptive']['final_union'])
            observed={name:observations(pool,draw,orders['uniform'],orders['fusion'],original) for name,pool in pools.items()}
            for name in names:series[name].append(observed[name])
            row=[]
            for name in names:
                if name.startswith('uniform:'):continue
                values=observed[name];row.append(values[1]-values[2])
                if not name.startswith('fusion:'):row.append(values[1]-values[3])
            differences.append(row);issues.append(issue);source_counts.append(len(named))
            for k in SIZES:choices[k][chosen[k]]=choices[k].get(chosen[k],0)+1
            if trace:trace.write(json.dumps({'issue':issue,'data_cutoff':cutoff,
                'weight_training_cutoff':forecast['weight_training_cutoff'],'source_pools':named,'rankings':orders,
                'selector':{'choices':chosen,**selection},'draw_numbers':sorted(draw),'observations':observed},separators=(',',':'))+'\n')
            # All current outcomes reach the selector only after pools were fixed.
            selector.observe(issue,[[observed[f'{method}:{k}'][1] for k in SIZES] for method in METHODS])
    finally:
        if trace:trace.close()
    if not issues:raise ValueError('无可评估期号')
    stats=inference(differences,keys,config,issues=issues)
    split=max(1,int(len(issues)*.8));split=min(split,len(issues)-1) if len(issues)>1 else 0
    selected={};holdkeys=[];holdvalues=[]
    for k in SIZES:
        eligible=[f'{m}:{k}' for m in ALL_METHODS if m!='uniform']
        winner=max(eligible,key=lambda name:sum(row[1] for row in series[name][:split]))
        selected[str(k)]={'name':winner,'development':summarize(series[winner][:split]) if split else None,
            'holdout':summarize(series[winner][split:]),'selected_using_through':issues[split-1] if split else None}
        holdkeys.extend([f'selected:{k}/minus_uniform',f'selected:{k}/minus_fusion'])
    for i in range(split,len(issues)):
        row=[]
        for k in SIZES:
            value=series[selected[str(k)]['name']][i];row.extend([value[1]-value[2],value[1]-value[3]])
        holdvalues.append(row)
    hold=inference(holdvalues,holdkeys,config,issues=issues[split:])
    allrows=[*stats['comparisons'].values(),*hold['comparisons'].values()]
    adjusted=adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1. for r in allrows],'holm')
    for row,p in zip(allrows,adjusted):row['p_holm_joint']=p if row['p_raw'] is not None else None
    blocks=np.array_split(np.arange(len(issues)),min(config.stability_blocks,len(issues)))
    summaries={name:{'mean':summarize(rows),'recent120':summarize(rows[-120:]),
        'stability':[{'first_issue':issues[int(b[0])],'last_issue':issues[int(b[-1])],
                      **summarize([rows[int(i)] for i in b])} for b in blocks]} for name,rows in series.items()}
    qualified=[]
    for k in SIZES:
        item=selected[str(k)];item['holdout_comparisons']={key:hold['comparisons'][f'selected:{k}/minus_{key}'] for key in ('uniform','fusion')}
        passed=all(r['p_holm_joint'] is not None and r['p_holm_joint']<.05 and r['effect']>=.2
                   and r['ci95'] and r['ci95'][0]>0 for r in item['holdout_comparisons'].values())
        item['historical_holdout_pass']=passed
        if passed:qualified.append(k)
    reference={str(k):uniform_pool_reference(k) for k in SIZES}
    return {'schema_version':1,'mode':'retrospective_exploratory','policy':POLICY,'config':config.to_dict(),
        'source':source_snapshot(),'history_sha256':history_digest(records),'periods':len(issues),
        'first_issue':issues[0],'last_issue':issues[-1],'source_pool_counts':sorted(set(source_counts)),
        'strategies':summaries,'inference':stats,'holdout_inference':hold,
        'joint_comparison_count':len(allrows),'holdout_first_issue':issues[split],
        'development_periods':split,'holdout_periods':len(issues)-split,'development_selected':selected,
        'empirical_frontier':empirical_frontier({n:s['mean'] for n,s in summaries.items() if s['mean']['max_size']<=70 and s['mean']['pool_size']>0}),
        'causal_selection_counts':{str(k):value for k,value in choices.items()},'uniform_reference':reference,
        'gate':{'qualified_sizes':qualified,'default_replacement_allowed':False,
                'reason':'历史探索及事后分段仍非未来预注册确认；仅通过联合校正与留出段的规则才可进入未来确认。'},
        'limitations':['61方案是固定v4模板的严格滚动回放，不能冒充早期实际冻结的38/47方案成绩。',
            '交集/阈值池大小变化，逐期按相同实际球数匹配均匀和原融合；空交集记0号0覆盖，密度不作0/0。',
            '全并集可能80号，仅作参照；有效档位10～70号，不推荐80号全包。',
            '不同方案及相同内容池高度相关，高频不等于独立预测证据；内容去重对照独立列出。',
            '80个号码不当作80个独立样本；所有全量及留出配对统一Holm校正。',
            '发展段选出的最高均值只在后20%留出段检验；另有仅用此前120期标签的因果选择器。',
            '缩池可能漏掉原推荐开奖号；并集去重只减少重复号码位置，不凭空提高每号码预测率。',
            '仅比较预先固定的110条规则，未穷举全部2^61源池子集；历史最高均值不是未来全局最优。']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--history',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False);trace=args.output/'trace-v1.jsonl.gz'
    report=evaluate(load_from_csv(args.history),ResearchConfig(),trace)
    report['trace_sha256']=hashlib.sha256(trace.read_bytes()).hexdigest();envelope=write_new(args.output/'report-v1.json',report)
    print(json.dumps({'periods':report['periods'],'profiles':len(report['strategies']),'comparisons':report['joint_comparison_count'],
        'gate':report['gate'],'tiers':report['development_selected'],'sha256':envelope['sha256']},ensure_ascii=False))


if __name__=='__main__':main()
