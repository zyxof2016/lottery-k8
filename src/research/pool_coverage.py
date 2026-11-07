"""Fixed pool-size ladder, strictly rolling, evaluated independently of prizes."""
import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv
from src.pool_cover import POOL_SIZES, TARGETS, pool_orders, uniform_pool_reference
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.statistics import inference


def evaluate(records, config, trace_path=None):
    metrics=('coverage_lift',*(f'at_least_{t}_lift' for t in TARGETS))
    names=[f'{basis}:{size}' for size in POOL_SIZES for basis in ('model','uniform')]
    keys=[f'{name}/{metric}' for name in names for metric in metrics]
    keys += [f'model_minus_uniform:{size}/{metric}' for size in POOL_SIZES for metric in metrics]
    series={name:[] for name in names};differences=[];issues=[];recent=[]
    prefix={basis:[] for basis in ('model','uniform')}
    draws={r.issue:r.numbers for r in records}
    trace=gzip.open(trace_path,'wt',encoding='utf-8') if trace_path else None
    try:
        for forecast in rolling_forecasts(records,config):
            if forecast['data_cutoff']>=forecast['issue']:
                raise ValueError('围选评估存在前视数据')
            orders=pool_orders(forecast,config.seed);draw=draws[forecast['issue']]
            observations={};row=[];minimum={}
            for basis,order in orders.items():
                ranks=sorted(i+1 for i,n in enumerate(order) if n in draw)
                minimum[basis]={str(t):ranks[t-1] for t in TARGETS}
                prefix[basis].append(minimum[basis])
            for size in POOL_SIZES:
                reference=uniform_pool_reference(size)
                for basis in ('model','uniform'):
                    name=f'{basis}:{size}';hits=len(set(orders[basis][:size])&draw)
                    item={'pool_size':size,'bets':(size+9)//10,'cost':2.*((size+9)//10),
                          'covered_winners':hits,'missed_count':20-hits,'draw_recall':hits/20,
                          'pool_precision':hits/size,'coverage_lift':hits-size/4}
                    for t in TARGETS:
                        item[f'at_least_{t}']=int(hits>=t)
                        item[f'at_least_{t}_lift']=int(hits>=t)-reference['targets'][str(t)]
                    item['full_cover']=int(hits==20)
                    series[name].append(item);observations[name]=item
                    row.extend(item[m] for m in metrics)
            row.extend(observations[f'model:{size}'][m]-observations[f'uniform:{size}'][m]
                       for size in POOL_SIZES for m in metrics)
            differences.append(row);issues.append(forecast['issue'])
            entry={'issue':forecast['issue'],'data_cutoff':forecast['data_cutoff'],
                   'weight_training_cutoff':forecast['weight_training_cutoff'],
                   'observations':observations,'minimum_prefix_for_targets':minimum}
            if trace:
                trace.write(json.dumps({**entry,'rankings':orders},ensure_ascii=False)+'\n')
            recent.append(entry);recent=recent[-20:]
    finally:
        if trace:trace.close()
    if not issues:
        raise ValueError('没有可评估的OOS期数')
    summaries={}
    for name,rows in series.items():
        def avg(block):
            return {k:float(np.mean([r[k] for r in block])) for k in rows[0]}
        summaries[name]={'mean':avg(rows),'recent120':avg(rows[-120:]),
                         'full_cover_count':sum(r['full_cover'] for r in rows),
                         'stability':[{'first_issue':issues[int(b[0])],'last_issue':issues[int(b[-1])],
                                       'periods':len(b),**avg([rows[int(i)] for i in b])}
                                      for b in np.array_split(np.arange(len(rows)),config.stability_blocks) if len(b)]}
    prefix_summary={basis:{str(t):{'mean':float(np.mean([r[str(t)] for r in rows])),
                         'median':float(np.median([r[str(t)] for r in rows])),
                         'p90':float(np.quantile([r[str(t)] for r in rows],.9)),
                         'min':min(r[str(t)] for r in rows),'max':max(r[str(t)] for r in rows)}
                          for t in TARGETS} for basis,rows in prefix.items()}
    return {'schema_version':1,'audit_scope':'exploratory_strict_rolling_replay_not_live_recommendations',
            'generated_at':datetime.now(timezone.utc).isoformat(),'source':source_snapshot(),
            'history_sha256':history_digest(records),'config':config.to_dict(),'periods':len(issues),
            'first_issue':issues[0],'last_issue':issues[-1],'pool_sizes':list(POOL_SIZES),'targets':list(TARGETS),
            'strategies':summaries,'minimum_prefix_summary':prefix_summary,'recent':recent,
            'uniform_reference':{str(s):uniform_pool_reference(s) for s in POOL_SIZES},
            'inference':inference(differences,keys,config,issues=issues),
            'selection_rule':'固定池大小梯度全量报告，不按历史成绩选种子、权重或停止日期，不事后扩池',
            'limitations':['严格滚动排除当前及未来开奖，历史探索不等于预注册确认。',
                           '全包含要求至少20个不同号码；小池无法保证包含全部开奖号。',
                           '最小排名前缀是开奖后复盘指标，不是当时推荐或前瞻所需池大小。',
                           '均匀精确概率不是模型置信度；候选池全包含不等于单注命中或盈利。',
                           '120项预设比较统一Holm校正；区间为单项区间，零经验变异不伪造区间。']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--history',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    trace=args.output/'trace.jsonl.gz'
    report=evaluate(load_from_csv(args.history),ResearchConfig(),trace)
    report['trace_sha256']=hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope=write_new(args.output/'report-v1.json',report)
    print(json.dumps({'periods':report['periods'],'family_size':report['inference']['family_size'],
                      'last_issue':report['last_issue'],'sha256':envelope['sha256']}))


if __name__=='__main__':
    main()
