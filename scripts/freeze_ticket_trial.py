"""Publish one operational research comparison beside an existing daily archive.

This does not modify daily archives, production selection, or saved betting
records. Calendar inference remains explicitly operational, not confirmation.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from src.fetcher import load_from_csv
from src.recommendations import CHINA, archive_interactive
from src.research.audit import aware_time, digest, history_digest, read_checked, write_new
from src.research.pipeline import number_evidence
from src.research.scoring import EXPERTS
from src.research.timestamp import stamp_file, verify_timestamp
from src.ticket_objective import METHODS, POLICY, allocate

LABELS={'rank_blocks':'排名分段','round_robin':'逐号轮转','top_heavy':'前十集中＋余号分散'}
RULES={'rank_blocks':'第1～10、11～20、21～30、31～40名各组成一注。',
       'round_robin':'按排名依次轮流分给四注，每注10号。',
       'top_heavy':'前10名独立一注，其余30名用三注蛇形分配。'}


def publication_stamp(path, published, cutoff):
    """Keep a first token; add evidence if its whole second precedes host fractions."""
    first=stamp_file(path)
    if published<=aware_time(first['signed_at'])<cutoff:
        return first,None
    supplemental=path.with_suffix(path.suffix+'.publication-order.tsr')
    if not supplemental.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            alias=Path(tmp)/'same-bytes.json'
            os.link(path,alias)
            # Obtain a genuinely later attestation of the same bytes. Neither
            # the original archive nor the first TSA response is overwritten.
            time.sleep(1.05)
            stamp_file(alias)
            try:
                os.link(alias.with_suffix('.json.tsr'),supplemental)
            except FileExistsError:
                pass
    later=verify_timestamp(path,supplemental)
    if not later or not published<=aware_time(later['signed_at'])<cutoff:
        raise ValueError('试验未能在操作截止前获得可核对发布顺序的独立签署')
    return later,supplemental


def build_plans(payload, archive_sha, allocator_source, study_sha):
    forecast=payload['forecast'];base=forecast['variants']['fusion_adaptive']
    ranking=base['fusion_ranking'];pool=set(ranking[:40])
    evidence=number_evidence(forecast,'fusion_adaptive')
    for row in evidence:
        row.update(reason='ticketed' if row['number'] in pool else 'below_candidate_cutoff',
            in_candidate_pool=row['number'] in pool,in_core=row['number'] in pool,rescued=False)
    plans=[]
    for method in METHODS[1:]:
        plans.append({'issue':payload['issue'],'mode':'single_multi','pick_n':10,
            'tickets':allocate(ranking[:40],method),'number_mode':'per_issue',
            'strategy_name':f'研究试验v1 · {LABELS[method]} · 未验证',
            'rationale':f'研究试验，尚未证明提高中奖率。沿用当日已冻结融合前40号，4注选十、8元、每号1次。{RULES[method]}与主方案作为替代构票对照。',
            'pool_evidence':evidence,
            'pool_metadata':{'basis':'model','objective':'ticket_objective_research_trial',
                'ranking':ranking,'pool_size':40,'data_cutoff':payload['data_cutoff'],
                'config':payload['settings']['research'],'expert_weights':dict(zip(EXPERTS,base['weights'])),
                'research_only':True,'allocation_method':method,'allocation_rule':RULES[method],
                'policy':dict(POLICY),'parent_daily_sha256':archive_sha,
                'parent_baseline_strategy':'efficiency:model:4','historical_study_sha256':study_sha,
                'allocation_source_sha256':hashlib.sha256(allocator_source.encode()).hexdigest(),
                'allocation_source_code':allocator_source}})
    return plans


def publish(data, allocator_source, study_sha, *, clock=lambda:datetime.now(timezone.utc), dry_run=False):
    records=load_from_csv(data/'kl8_history.csv')
    issue=f'{int(records[-1].issue)+1:07d}'
    daily=data/f'recommendations/daily/{issue}.json'
    envelope=read_checked(daily);payload=envelope['payload']
    now=clock().astimezone(CHINA)
    cutoff=aware_time(payload['operational_cutoff'])
    if (payload['issue']!=issue or payload['data_cutoff']!=records[-1].issue
            or payload['input_history_sha256']!=history_digest(records)
            or payload['expected_draw_date']!=now.date().isoformat()
            or now>=cutoff or aware_time(payload['published_at'])>now):
        raise ValueError('只允许在父档案对应的未开奖日、操作截止前发布研究试验')
    stamp=verify_timestamp(daily)
    if (not stamp or not aware_time(payload['published_at'])<=aware_time(stamp['signed_at'])<cutoff):
        raise ValueError('父每日档案缺少及时独立签署')
    manifest=data/f'research_runs/ticket-objective-trial-v1/{issue}.json'
    if manifest.exists():
        prior=read_checked(manifest)['payload']
        if (prior['parent_daily_sha256']!=envelope['sha256'] or prior['historical_study_sha256']!=study_sha
                or prior['policy']!=dict(POLICY)):
            raise ValueError('既有试验来源或规则不同，禁止覆盖')
        for item in prior['archives']:
            path=data/f'recommendations/interactive/{issue}/{item["archive_id"]}.json'
            child=read_checked(path)
            if (child['sha256']!=item['sha256'] or child['payload']['plan']['pool_metadata']['allocation_source_sha256']
                    !=hashlib.sha256(allocator_source.encode()).hexdigest()):
                raise ValueError('既有试验与冻结实现不一致')
        if not dry_run:stamp_file(manifest)
        return prior
    plans=build_plans(payload,envelope['sha256'],allocator_source,study_sha)
    if dry_run:
        return {'status':'preview','issue':issue,'plans':plans}
    results=[]
    for plan in plans:
        current=clock().astimezone(CHINA)
        if current>=cutoff or current<now or history_digest(load_from_csv(data/'kl8_history.csv'))!=payload['input_history_sha256']:
            raise ValueError('发布途中到达截止、时钟倒退或输入已变化')
        archived=archive_interactive(data,plan,records,clock=clock)
        path=data/f'recommendations/interactive/{issue}/{archived["archive_id"]}.json'
        path.chmod(0o644)
        actual=read_checked(path)
        if actual['payload']['known_outcome_at_generation'] or actual['payload']['plan']!=plan:
            raise ValueError('试验档案已知开奖结果或与本次固定规则不符')
        stamped,supplemental=publication_stamp(path,aware_time(actual['payload']['published_at']),cutoff)
        path.with_suffix('.json.tsr').chmod(0o644)
        if supplemental:supplemental.chmod(0o644)
        results.append({**archived,'strategy':plan['strategy_name'],
            'sha256':actual['sha256'],'timestamp':stamped,
            'supplemental_timestamp_file':str(supplemental.relative_to(data)) if supplemental else None,
            'method':plan['pool_metadata']['allocation_method']})
    result={'schema_version':1,'issue':issue,'research_only':True,'default_replacement_allowed':False,
        'scope':'operational_prospective_trial_not_preregistered_confirmation',
        'parent_daily_sha256':envelope['sha256'],'historical_study_sha256':study_sha,
        'data_cutoff':payload['data_cutoff'],'operational_cutoff':payload['operational_cutoff'],
        'schedule_verified':False,'policy':dict(POLICY),'archives':results}
    if manifest.exists():
        if read_checked(manifest)['payload']!=result:
            raise ValueError('既有试验清单与当前结果不符，禁止覆盖')
    else:
        write_new(manifest,result)
    manifest.chmod(0o644)
    stamp_file(manifest)
    manifest.with_suffix('.json.tsr').chmod(0o644)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--allocator-source',type=Path,required=True)
    p.add_argument('--study-sha256',required=True)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    if len(args.study_sha256)!=64 or any(n not in '0123456789abcdef' for n in args.study_sha256):
        raise ValueError('需要研究报告内容摘要')
    result=publish(args.data,args.allocator_source.read_text(),args.study_sha256,dry_run=not args.publish)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
