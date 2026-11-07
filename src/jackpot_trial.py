"""A separately signed pick-ten jackpot experiment; original pools stay immutable."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from src import pool11_trial
from src.jackpot import NAME, LABEL, certificate, comparison, generate, observation
from src.optimizer import generate_optimized_portfolio
from src.play_math import expand_compound
from src.probability import portfolio_top
from src.prospective_review import _proof
from src.recommendations import CHINA, review_tickets
from src.prizes import load_official_prizes
from src.fetcher import load_from_csv
from src.research.audit import aware_time, digest, history_digest, read_checked, registry_lock, write_new
from src.research.timestamp import publication_evidence, verify_timestamp

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT/'src/web/static/research/jackpot-v1.json'
DIRECTORY = 'research_runs/jackpot-trial-v1'
SOURCE_FILES = tuple(dict.fromkeys((*pool11_trial.SOURCE_FILES, 'src/jackpot.py', 'src/jackpot_trial.py',
    'src/probability.py', 'src/play_math.py', 'src/web/static/research/jackpot-v1.json')))
KEYS = [NAME, 'legacy_spread', *('full:'+key for key in pool11_trial.POLICY['candidates'])]
POLICY = {'version':1, 'primary_metric':'at_least_one_pick10_ticket_hits_10',
    'secondary_metrics':['max_hits','at_least9','at_least8'], 'candidates':KEYS,
    'pick_n':10, 'bets':11, 'cost':22, 'seed_search':False,
    'scope':'prospective_exploratory_jackpot_trial_not_statistical_confirmation',
    'model_replacement_allowed':False, 'near_hits_are_not_jackpot_evidence':True}


def directory(data):return data/DIRECTORY


def source_hashes():
    return {name:hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def publication_clock(clock, signed_at, cutoff):
    """Wait out small TSA clock skew; never assign a future publication time."""
    published=clock().astimezone(CHINA);gap=(signed_at-published).total_seconds()
    if gap>2:raise ValueError('协议时间戳领先主机过多，请稍后重试')
    if gap>0:
        time.sleep(gap+.02)
        published=clock().astimezone(CHINA)
    if published<signed_at or published>=cutoff:
        raise ValueError('协议签署后主机时钟未追上或已到截止，禁止发布')
    return published


def inputs(data, issue, records):
    protocol_path=pool11_trial.directory(data)/'protocol.json'
    protocol=read_checked(protocol_path)
    parent,models,pp,mp=pool11_trial.inputs(data,issue,records,protocol['payload']['source'])
    path=pool11_trial.directory(data)/(issue+'.json');source=read_checked(path);p=source['payload']
    if (p['kind']!='pool11_prospective_trial' or p['issue']!=issue or p.get('research_only') is not True
            or p['protocol_sha256']!=protocol['sha256'] or p['parent_daily_sha256']!=parent['sha256']
            or p['model_sha256']!=models['sha256'] or p['candidates']!=pool11_trial.candidates(parent,models)):
        raise ValueError('头奖试验的原11号来源或票组不一致')
    draw=next((r for r in records if r.issue==issue),None)
    proof=_proof(path,p,records,draw)
    reasons=list(dict.fromkeys(proof['exclusion_reasons']+pp['exclusion_reasons']+mp['exclusion_reasons']))
    proto_proof=publication_evidence(protocol_path,protocol['payload']['published_at'],protocol['payload']['operational_cutoff'])
    if (not proto_proof['publication_order_verified'] or issue<protocol['payload']['first_issue']
            or proto_proof['timestamp'] and aware_time(proto_proof['timestamp']['signed_at'])>aware_time(p['published_at'])):
        reasons.append('原11号协议未在来源发布前有效签署')
    return parent,source,reasons


def plans(parent, source):
    p=parent['payload'];issue=p['issue'];seed=p['settings']['research']['seed']
    balanced=generate(issue,seed)
    rows=[{'key':NAME,'label':LABEL,'tickets':balanced,'certificate':certificate(balanced),
           'basis':'uniform_near_union_bound_structure_not_prediction'},
          {'key':'legacy_spread','label':'已有11注分散单式',
           'tickets':generate_optimized_portfolio(issue,seed,'disjoint_11',per_issue=True)[1],
           'basis':'existing_spread_structure'}]
    for row in source['payload']['candidates']:
        rows.append({'key':'full:'+row['key'],'label':row['label']+' · 完整11码复式',
                     'tickets':expand_compound(10,row['pool_numbers']),
                     'score_flat':row['score_flat'],'basis':'actual_sealed_11_number_pool_complete_compound'})
    if [r['key'] for r in rows]!=KEYS:raise ValueError('头奖试验缺少固定对照')
    return rows


def publish(data, *, clock=lambda:datetime.now(timezone.utc)):
    config_path=data/'research-trials.json'
    if not config_path.exists() or json.loads(config_path.read_text()).get('enabled') is not True:
        return {'status':'unconfigured','research_only':True}
    token=verify_timestamp(config_path);now=clock().astimezone(CHINA)
    if not token or aware_time(token['signed_at'])>now:raise ValueError('头奖试验需要已生效签署配置')
    records=load_from_csv(data/'kl8_history.csv')
    if not records or records[-1].draw_date!=now.date()-timedelta(days=1):
        return {'status':'waiting_for_history','research_only':True}
    issue=f'{int(records[-1].issue)+1:07d}';base={'issue':issue,'research_only':True,'model_replacement_allowed':False}
    if not (pool11_trial.directory(data)/(issue+'.json')).exists():return {**base,'status':'waiting_for_pool11'}
    parent,source,reasons=inputs(data,issue,records);p=parent['payload'];cutoff=aware_time(p['operational_cutoff'])
    if reasons:raise ValueError('头奖试验的原始来源未通过事前校验：'+'；'.join(reasons))
    study=read_checked(STUDY)
    for name,sha in study['payload']['source'].items():
        if hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()!=sha:raise ValueError('头奖研究实现与报告不一致')
    root=directory(data);root.mkdir(parents=True,exist_ok=True)
    from scripts.freeze_ticket_trial import publication_stamp
    with registry_lock(root):
        path=root/(issue+'.json');protocol_path=root/'protocol.json'
        if path.exists():
            period=next((r for r in review(data,1)['periods'] if r['issue']==issue),None)
            if period and period['timing_eligible']:return {**base,'status':'already_frozen','verified_rows':len(period['rows'])}
        current=clock().astimezone(CHINA)
        if current<now or current>=cutoff or p['expected_draw_date']!=current.date().isoformat():
            return {**base,'status':'missed_cutoff'}
        if protocol_path.exists():
            protocol=read_checked(protocol_path)
            if (protocol['payload']['policy']!=POLICY or protocol['payload']['source']!=source_hashes()
                    or protocol['payload']['study_sha256']!=study['sha256']):
                raise ValueError('头奖试验实现、研究或规则变化，须建立新版本')
        else:
            protocol=write_new(protocol_path,{'policy':POLICY,'source':source_hashes(),'study_sha256':study['sha256'],
                'published_at':current.isoformat(),'operational_cutoff':p['operational_cutoff'],'first_issue':issue,'research_only':True})
        proto=protocol['payload'];proto_cutoff=aware_time(proto['operational_cutoff'])
        proof=publication_evidence(protocol_path,proto['published_at'],proto['operational_cutoff'])
        if not proof['publication_order_verified']:
            if clock().astimezone(CHINA)>=proto_cutoff:raise ValueError('头奖协议截止后禁止补签')
            publication_stamp(protocol_path,aware_time(proto['published_at']),proto_cutoff)
        selected=plans(parent,source)
        proof=publication_evidence(protocol_path,proto['published_at'],proto['operational_cutoff'])
        if not proof['publication_order_verified']:raise ValueError('头奖协议签署顺序无效')
        published=publication_clock(clock,aware_time(proof['timestamp']['signed_at']),cutoff)
        if (published<current or published>=cutoff or not proof['publication_order_verified']
                or aware_time(proof['timestamp']['signed_at'])>published
                or history_digest(load_from_csv(data/'kl8_history.csv'))!=p['input_history_sha256']):
            raise ValueError('头奖发布期间截止、历史变化或签署顺序无效')
        if path.exists():
            existing=read_checked(path)['payload']
            if (existing['protocol_sha256']!=protocol['sha256'] or existing['parent_daily_sha256']!=parent['sha256']
                    or existing['pool11_sha256']!=source['sha256'] or existing['plans']!=selected):
                raise ValueError('既有头奖试验来源不同，禁止覆盖')
        else:
            write_new(path,{'schema_version':1,'kind':'jackpot_prospective_trial','issue':issue,
                'published_at':published.isoformat(),'operational_cutoff':p['operational_cutoff'],
                'expected_draw_date':p['expected_draw_date'],'known_outcome_at_generation':False,
                'data_cutoff':p['data_cutoff'],'input_history_sha256':p['input_history_sha256'],
                'parent_daily_sha256':parent['sha256'],'pool11_sha256':source['sha256'],
                'protocol_sha256':protocol['sha256'],'research_only':True,'plans':selected,
                'model_replacement_allowed':False})
        value=read_checked(path)['payload']
        if clock().astimezone(CHINA)>=cutoff:return {**base,'status':'missed_cutoff'}
        publication_stamp(path,aware_time(value['published_at']),cutoff)
        period=next(r for r in review(data,1)['periods'] if r['issue']==issue)
        if not period['timing_eligible']:raise ValueError('头奖试验签署后未通过校验')
        return {**base,'status':'frozen','verified_rows':len(period['rows'])}


def review(data,limit=30):
    if type(limit) is not int or not 1<=limit<=120:raise ValueError('头奖跟踪窗口须为1～120期')
    root=directory(data);protocol_path=root/'protocol.json'
    if not protocol_path.exists():return {'available':False,'periods':[],'summaries':[],'model_replacement_allowed':False}
    protocol=read_checked(protocol_path);proto=protocol['payload']
    if proto['policy']!=POLICY:raise ValueError('头奖试验规则版本不一致')
    proto_proof=publication_evidence(protocol_path,proto['published_at'],proto['operational_cutoff'])
    records=load_from_csv(data/'kl8_history.csv');draws={r.issue:r for r in records};periods=[]
    paths=sorted((p for p in root.glob('*.json') if re.fullmatch(r'\d{7}',p.stem)),reverse=True)[:limit]
    for path in paths:
        e=read_checked(path);p=e['payload'];issue=path.stem;parent,source,reasons=inputs(data,issue,records)
        if (p['kind']!='jackpot_prospective_trial' or p['issue']!=issue or p.get('research_only') is not True
                or p.get('known_outcome_at_generation') is not False or p.get('model_replacement_allowed') is not False
                or p['protocol_sha256']!=protocol['sha256'] or p['parent_daily_sha256']!=parent['sha256']
                or p['pool11_sha256']!=source['sha256'] or p['plans']!=plans(parent,source)
                or p['data_cutoff']!=parent['payload']['data_cutoff']
                or p['expected_draw_date']!=parent['payload']['expected_draw_date']
                or p['operational_cutoff']!=parent['payload']['operational_cutoff']):
            raise ValueError('头奖试验的实际票组或来源不一致')
        draw=draws.get(issue);proof=_proof(path,p,records,draw)
        reasons=list(dict.fromkeys(reasons+proof['exclusion_reasons']))
        if (not proto_proof['publication_order_verified'] or issue<proto['first_issue']
                or proto_proof['timestamp'] and aware_time(proto_proof['timestamp']['signed_at'])>aware_time(p['published_at'])):
            reasons.append('头奖协议未在候选发布前有效签署')
        rows=[];official=load_official_prizes(data,issue,draw)
        for plan in p['plans']:
            detail=review_tickets(plan['tickets'],draw.numbers if draw else None,issue=issue,official=official)
            if detail['summary']['bets']!=11 or detail['summary']['cost']!=22:
                raise ValueError('头奖试验必须保持11注、22元')
            top=portfolio_top(plan['tickets']);numbers=sorted({n for t in plan['tickets'] for n in t})
            rows.append({**plan,**observation(plan['tickets'],draw.numbers if draw else None),
                'summary':detail['summary'],'distinct_tickets':len({tuple(t) for t in plan['tickets']}),
                'uniform_top_probability':top['value'],'uniform_top_odds':1/top['value'],
                'pool':{'id':digest({'issue':issue,'source':e['sha256'],'key':plan['key']}),
                    'label':issue+' · 头奖试验 · '+plan['label']+' · 票组并集', 'numbers':numbers,
                    'source':{'kind':'research_trial','issue':issue,'archive':'jackpot:'+issue,
                              'strategy':plan['key'],'sha256':e['sha256'],'captured_at':p['published_at']}}})
        periods.append({'issue':issue,'status':'pending' if draw is None else 'settled','timing_eligible':not reasons,
            'eligible':draw is not None and not reasons,'exclusion_reasons':reasons,'proof':proof,
            'published_at':p['published_at'],'source_sha256':e['sha256'],
            'raw_file':'/api/recommendations/jackpot-trial/files/'+path.name,'rows':rows})
    eligible=[p for p in periods if p['eligible']];summaries=[]
    for key in KEYS:
        rows=[next(r for r in p['rows'] if r['key']==key) for p in eligible]
        summaries.append({'key':key,'periods':len(rows),'issues':[p['issue'] for p in eligible],
            'head_periods':sum(r['has_top'] for r in rows),'at_least9_periods':sum(r['at_least9'] for r in rows),
            'at_least8_periods':sum(r['at_least8'] for r in rows),
            'mean_max_hits':sum(r['max_hits'] for r in rows)/len(rows) if rows else None,
            'uniform_expected_head_periods':sum(r['uniform_top_probability'] for r in rows)})
    report={'available':True,'policy':POLICY,'periods':periods,'summaries':summaries,
        'eligible_periods':len(eligible),'pending_periods':sum(p['status']=='pending' for p in periods),
        'protocol_file':'/api/recommendations/jackpot-trial/files/protocol.json','protocol_sha256':protocol['sha256'],
        'inference':None,'head_prediction_advantage_established':False,'model_replacement_allowed':False,
        'note':'目标仅为至少一注选十中十。每行是11注、22元的替代方案，不是合计购买全部行。'
               '均衡结构的均匀基准约1/81万，与已有分散11注几乎相同；不把模型评分当全中概率。'
               '原2007期各候选均无头奖，近失或号码池覆盖不能替代全中证据。'
               '仅统计本协议之后事前签署的实际共同期；待开奖不计0分，短期零头奖不构成模型优劣结论。'
               '浮动奖额按官方公布核算；期号日期沿用原日档案推算，不属于正式预注册确认。'}
    return {**report,'content_sha256':digest(report)}
