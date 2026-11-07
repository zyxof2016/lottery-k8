"""Evaluate fixed same-pool allocations from the sealed causal number trace."""
import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv
from src.prizes import current_rules
from src.research.audit import history_digest, read_checked, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.statistics import adjust_pvalues, inference
from src.research.timestamp import verify_timestamp
from src.ticket_objective import METHODS, POLICY, allocate, exact_uniform_reference, observations

METRICS=('at_least5','at_least6','any_prize','max_hits','fixed_prize')


def evaluate(rows, config):
    series={m:[] for m in METHODS};differences=[];issues=[];nulls=[]
    keys=[f'{m}/minus_{ref}/{metric}' for m in METHODS[1:] for metric in METRICS for ref in ('snake','uniform')]
    latest=None
    for row in rows:
        issue=row['issue'];ranking=row['ranking'];draw=set(row['draw_numbers'])
        if (len(ranking)!=80 or set(ranking)!=set(range(1,81)) or len(draw)!=20
                or any(type(n) is not int or not 1<=n<=80 for n in draw)
                or row['data_cutoff']>=issue or (issues and issue<=issues[-1])):
            raise ValueError('研究轨迹的排名、标签、先后顺序或截止期无效')
        null=exact_uniform_reference(not current_rules(issue));nulls.append(null)
        tickets={m:allocate(ranking[:40],m) for m in METHODS}
        actual={m:observations(tickets[m],draw,issue) for m in METHODS}
        assert len({r['covered_winners'] for r in actual.values()})==1
        for m in METHODS:series[m].append(actual[m])
        differences.append([actual[m][metric]-(actual['snake'][metric] if ref=='snake' else null[metric])
                            for m in METHODS[1:] for metric in METRICS for ref in ('snake','uniform')])
        issues.append(issue)
        latest={'issue':issue,'draw_numbers':sorted(draw),'ranking':ranking,
            'methods':{m:{'tickets':tickets[m],**actual[m]} for m in METHODS},
            'new_methods_actual_issued':False}
    if len(issues)<2:raise ValueError('需要至少两期轨迹')
    cfg=replace(config,pick_n=10,tickets=4,top_k=40,rescue_slots=0)
    split=max(1,min(len(issues)-1,int(.8*len(issues))))
    full=inference(differences,keys,cfg,issues=issues)
    final=inference(differences[split:],keys,cfg,issues=issues[split:])
    comparisons=[*full['comparisons'].values(),*final['comparisons'].values()]
    for row,p in zip(comparisons,adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1. for r in comparisons])):
        row['p_holm_joint']=p if row['p_raw'] is not None else None
    def mean(rows):
        keys=[k for k,v in rows[0].items() if isinstance(v,(int,float))]
        return {'periods':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in keys}}
    blocks=np.array_split(np.arange(len(issues)),4)
    summaries={m:{'mean':mean(v),'final_segment':mean(v[split:]),'recent120':mean(v[-120:]),
        'stability':[mean([v[int(i)] for i in b]) for b in blocks if len(b)]} for m,v in series.items()}
    gates={}
    for m in METHODS[1:]:
        tests=[final['comparisons'][f'{m}/minus_{ref}/at_least5'] for ref in ('snake','uniform')]
        passed=all(c['effect']>=POLICY['minimum_effect'] and c['ci95'] and c['ci95'][0]>0
                   and c['p_holm_joint'] is not None and c['p_holm_joint']<.05 for c in tests)
        stable=all(a['at_least5']>b['at_least5'] for a,b in zip(summaries[m]['stability'],summaries['snake']['stability']))
        gates[m]={'historical_pass':passed and stable,'default_replacement_allowed':False}
    return {'schema_version':1,'mode':'retrospective_exploratory','policy':dict(POLICY),
        'periods':len(issues),'first_issue':issues[0],'last_issue':issues[-1],
        'final_segment_first_issue':issues[split],'final_segment_periods':len(issues)-split,
        'strategies':summaries,'inference':full,'final_segment_inference':final,
        'joint_comparison_count':len(comparisons),'gates':gates,
        'historically_qualified_methods':[m for m,g in gates.items() if g['historical_pass']],
        'default_replacement_allowed':False,'uniform_reference':{
            'legacy':exact_uniform_reference(True),'current':exact_uniform_reference(False)},
        'latest_replay':latest,'config':cfg.to_dict(),'source':source_snapshot(),
        'limitations':['仅改变同一40号池的4注构票，不提高号码池的选号准确度，也不增加号码或预算。',
            '新方法的历史票组都是事后研究回放，不是当时实际发布的推荐。',
            '历史已经探索，末20%仍不是未触碰留出；60项联合校正不补偿其它既往实验。',
            '主指标为至少一注中5个及以上，零命中返奖单列；均匀参照是四组不重叠选十的精确联合超几何分布。',
            '固定奖金不含浮动奖、额外派奖与限赔；稀有奖档事件不足时禁止奖金显著性判断。',
            '候选须通过预登记未来验证才考虑替换默认，不按最近一期奖金挑选方法。']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--history',type=Path,required=True)
    p.add_argument('--latest-archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    source=read_checked(args.source/'report-v1.json');report=source['payload']
    assert verify_timestamp(args.source/'report-v1.json')
    trace=args.source/'trace-v1.jsonl.gz'
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==report['trace_sha256']
    records=load_from_csv(args.history)
    assert history_digest(records[:-1])==report['history_sha256']
    latest=read_checked(args.latest_archive)
    payload=latest['payload'];record=records[-1]
    assert payload['issue']==record.issue and payload['input_history_sha256']==history_digest(records[:-1])
    rows=[]
    with gzip.open(trace,'rt') as f:
        for line in f:
            row=json.loads(line);i=len(rows)+100
            assert row['issue']==records[i].issue and row['draw_numbers']==sorted(records[i].numbers)
            rows.append({'issue':row['issue'],'data_cutoff':row['data_cutoff'],
                         'ranking':row['rankings']['fusion'],'draw_numbers':row['draw_numbers']})
    assert len(rows)==report['periods']
    rows.append({'issue':record.issue,'data_cutoff':payload['data_cutoff'],
        'ranking':payload['forecast']['variants']['fusion_adaptive']['fusion_ranking'],
        'draw_numbers':sorted(record.numbers)})
    result=evaluate(rows,ResearchConfig(**report['config']))
    result.update(input_history_sha256=history_digest(records),source_report_sha256=source['sha256'],
        source_trace_sha256=report['trace_sha256'],latest_daily_archive_sha256=latest['sha256'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    envelope=write_new(args.output/'report-v1.json',result)
    print(json.dumps({'sha256':envelope['sha256'],'periods':result['periods'],
        'qualified':result['historically_qualified_methods'],'latest':result['latest_replay'],
        'means':{m:r['mean'] for m,r in result['strategies'].items()}},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
