import gzip,json,hashlib,time
from pathlib import Path
import numpy as np
from src.research.config import ResearchConfig
from src.research.statistics import inference,adjust_pvalues

import argparse
from src.complementarity import complementary_order
from src.research.audit import write_new, read_checked
from src.research.timestamp import verify_timestamp
parser=argparse.ArgumentParser();parser.add_argument('--trace',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
policy={'version': 1, 'mode': 'retrospective_exploratory_not_preregistered', 'sizes': [30, 40, 50], 'candidates': ['core30_balanced', 'core30_round_robin', 'core20_balanced', 'core0_balanced'], 'balanced_rule': 'At each step maximize sum_i(1[n in expert_i]/(1+already_selected_in_expert_i)); frozen fusion rank breaks ties; use exactly seven single-model final pools from the same rolling forecast.', 'round_robin_rule': 'Cycle expert names ascending; each nominates its highest frozen-fusion-ranked unselected number; stop at requested size; fill by frozen fusion rank if expert union exhausted.', 'holdout': 'First80percent develop, last20percent evaluate selected per size; history already explored, not untouched confirmation.', 'inference': 'Paired draw-unit block20, bootstrap4999, joint Holm for 24 full and6 holdout comparisons; CI marginal.', 'default_replacement_allowed': False}
sizes=policy['sizes'];methods=policy['candidates']
source=args.trace
source_report=read_checked(source.with_name('report-v1.json'))
source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
if source_sha!=source_report['payload']['trace_sha256']:raise ValueError('输入研究轨迹摘要不匹配')
source_stamp=verify_timestamp(source.with_name('report-v1.json'))
records=[];allobs={f'{m}:{k}':[] for m in (*methods,'fusion','uniform') for k in sizes};differences=[];keys=[f'{m}:{k}/minus_{ref}' for k in sizes for m in methods for ref in ('fusion','uniform')]

def order(row,core,round_robin=False):
 return complementary_order(row['source_pools'],row['rankings']['fusion'],core,'round_robin' if round_robin else 'balanced')


def summarize(rows):
 a=np.array(rows,float)
 return {'periods':len(a),'mean_hits':float(a[:,0].mean()),'at_least15':float((a[:,0]>=15).mean()),'at_least18':float((a[:,0]>=18).mean()),'mean_dropped_original_winners':float(a[:,1].mean()),'mean_added_original_winners':float(a[:,2].mean())}

start=time.monotonic()
with gzip.open(source,'rt') as f:
 for line in f:
  r=json.loads(line);assert r['data_cutoff']<r['issue'];base=set(r['source_pools']['fusion_adaptive'])
  if records and r['issue']<=records[-1]:raise ValueError('输入研究期号须严格递增')
  if r.get('weight_training_cutoff') and r['weight_training_cutoff']>=r['issue']:raise ValueError('权重存在前视输入')
  orders={'core30_balanced':order(r,30),'core30_round_robin':order(r,30,True),'core20_balanced':order(r,20),'core0_balanced':order(r,0),'fusion':r['rankings']['fusion'],'uniform':r['rankings']['uniform']}
  draw=set(r['draw_numbers'])
  if len(draw)!=20 or any(type(n) is not int or not 1<=n<=80 for n in draw):raise ValueError('研究标签须为20个不同的有效号码')
  observed={}
  for k in sizes:
   for m,rank in orders.items():
    pool=set(rank[:k]);assert len(pool)==k
    if m.startswith('core30'):assert base<=pool
    v=[len(pool&draw),len((base-pool)&draw),len((pool-base)&draw)];observed[f'{m}:{k}']=v;allobs[f'{m}:{k}'].append(v)
  differences.append([observed[f'{m}:{k}'][0]-observed[f'{ref}:{k}'][0] for k in sizes for m in methods for ref in ('fusion','uniform')]);records.append(r['issue'])
  if len(records)%500==0:print('processed',len(records),flush=True)
if len(records)!=source_report['payload']['periods']:raise ValueError('轨迹期数与输入报告不一致')
cfg=ResearchConfig(**source_report['payload']['config']);stats=inference(differences,keys,cfg,issues=records);split=int(len(records)*.8)
selected={str(k):max(methods,key=lambda m:sum(r[0] for r in allobs[f'{m}:{k}'][:split])) for k in sizes}
holdkeys=[f'selected:{k}/minus_{ref}' for k in sizes for ref in ('fusion','uniform')]
holdvalues=[[allobs[f'{selected[str(k)]}:{k}'][i][0]-allobs[f'{ref}:{k}'][i][0] for k in sizes for ref in ('fusion','uniform')] for i in range(split,len(records))]
hold=inference(holdvalues,holdkeys,cfg,issues=records[split:]);comparisons=[*stats['comparisons'].values(),*hold['comparisons'].values()]
for row,p in zip(comparisons,adjust_pvalues([v['p_raw'] if v['p_raw'] is not None else 1 for v in comparisons])):row['p_holm_joint']=p if row['p_raw'] is not None else None
blocks=np.array_split(np.arange(len(records)),4)
summaries={n:{'mean':summarize(v),'recent120':summarize(v[-120:]),'stability':[summarize([v[int(i)] for i in b]) for b in blocks]} for n,v in allobs.items()}
qual=[]
for k in sizes:
 checks=[hold['comparisons'][f'selected:{k}/minus_{ref}'] for ref in ('fusion','uniform')]
 if all(c['effect']>=.2 and c['ci95'] and c['ci95'][0]>0 and c['p_holm_joint'] is not None and c['p_holm_joint']<.05 for c in checks):qual.append(k)
report={'policy':policy,'trace_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'periods':len(records),'first_issue':records[0],'last_issue':records[-1],'development_periods':split,'development_cutoff':records[split-1],'holdout_first_issue':records[split],'holdout_periods':len(records)-split,'strategies':summaries,'inference':stats,'holdout_inference':hold,'joint_comparisons':len(comparisons),'selected':selected,'historically_qualified_sizes':qual,'default_replacement_allowed':False,'seconds':time.monotonic()-start}
report['analysis_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
report['selector_source_sha256']=hashlib.sha256(Path(__import__('src.complementarity',fromlist=['__file__']).__file__).read_bytes()).hexdigest()
report['config']=cfg.to_dict()
report['source_report_sha256']=source_report['sha256']
report['source_report_timestamp']=source_stamp
report['limitations']=['输入是61方案v4模板的严格滚动研究轨迹，不是这些历史期真实发布的每日推荐。',
 '本轮探索及事后分段不等于未探索留出或未来预注册确认；30项校正不补偿此前尝试。',
 '候选规则只输入此前冻结的池及排名，当前开奖标签在取号后才用于评价。',
 '保留原30号可避免丢弃原已覆盖号，但不保证新增号命中或中奖奖金增加。']
write_new(root/'report-v1.json',report)
print(json.dumps({'periods':len(records),'joint_comparisons':len(comparisons),'qualified':qual,'selected':selected,'mean':{n:v['mean']['mean_hits'] for n,v in summaries.items()},'holdout':hold['comparisons'],'seconds':time.monotonic()-start},ensure_ascii=False),flush=True)
