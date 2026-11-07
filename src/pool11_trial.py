"""Publish and review equal-budget 11-number trials from already sealed rankings."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re

from src.compound11 import omission_weights
from src.fetcher import load_from_csv
from src.optimizer import _deterministic_permutation
from src.prizes import load_official_prizes
from src.prospective_review import MODELS, _proof, _ranking
from src.recommendations import CHINA, review_tickets
from src.research.audit import aware_time, digest, history_digest, read_checked, registry_lock, write_new
from src.research.pool11_accuracy import pool_tickets
from src.research.timestamp import publication_evidence, verify_timestamp
from src.trial_diagnostics import score_evidence

PROJECT = Path(__file__).resolve().parents[1]
DIRECTORY = 'research_runs/pool11-trial-v1'
SOURCE_FILES = ('src/pool11_trial.py', 'src/research/pool11_accuracy.py', 'src/compound11.py',
                'src/optimizer.py', 'src/number_predictor.py', 'src/research/number_accuracy.py')
POLICY = {'version': 1, 'pool_size': 11, 'pick_n': 10, 'bets': 11, 'cost': 22,
          'allocation': [8, 1, 1, 1],
          'candidates': ['original', 'uniform', 'fusion', *MODELS],
          'primary_metric': 'pool_hits', 'secondary_metrics': ['break_even', 'profitable'],
          'minimum_observation_periods': 60, 'default_replacement_allowed': False,
          'scope': 'operational_prospective_monitor_not_preregistered_confirmation',
          'selection': 'All fixed candidates retained; no seed, parameter or recent-winner selection.'}


def directory(data):
    return data / DIRECTORY


def source_hashes():
    return {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def candidates(parent, models):
    """No draw is accepted here. Membership and omission order precede the outcome."""
    p, f = parent['payload'], models['payload']['forecast']
    issue, seed = p['issue'], p['settings']['research']['seed']
    original = p['presets']['preset:compound11_return']['tickets']
    pool, weights = omission_weights(original)
    if len(original) != 11 or sorted(w for w in weights if w) != [1, 1, 1, 8]:
        raise ValueError('原11号回本票组的预算或倍数不一致')
    ranked = {'uniform': _deterministic_permutation(f'pool11_uniform:v1:{seed}:{issue}', 80),
              'fusion': _ranking(p['forecast']['variants']['fusion_adaptive']['fusion_ranking'])}
    if set(f['models']) != set(MODELS):
        raise ValueError('11号试验须保留全部固定选号候选')
    ranked.update({key: _ranking(value['ranking']) for key, value in f['models'].items()})
    rows = [{'key': 'original', 'label': '原实际11号池', 'pool_numbers': pool,
             'tickets': original, 'score_flat': None, 'basis': 'actual_daily_return_tickets'}]
    for key, ranking in ranked.items():
        evidence = score_evidence(f['models'][key].get('probabilities'), ranking, 11)[0] if key in MODELS else {}
        rows.append({'key': key, 'label': {'uniform': '固定均匀对照', 'fusion': '原融合前11号', **MODELS}[key],
                     'pool_numbers': sorted(ranking[:11]), 'tickets': pool_tickets(ranking[:11], issue, seed),
                     'score_flat': evidence.get('flat'), 'basis': 'sealed_ranking_top11', 'ranking': ranking})
    return rows


def inputs(data, issue, records, source):
    parent_path = data / f'recommendations/daily/{issue}.json'
    model_path = data / f'research_runs/number-model-trial-v1/{issue}.json'
    parent, models = read_checked(parent_path), read_checked(model_path)
    p, m = parent['payload'], models['payload']
    if (p.get('kind') != 'daily' or p['issue'] != issue or m['issue'] != issue
            or m.get('kind') != 'prospective_research_forecasts'
            or m.get('research_only') is not True or m.get('known_outcome_at_generation') is not False
            or m.get('candidate_source') != {n: source[n] for n in ('src/number_predictor.py', 'src/research/number_accuracy.py')}
            or m['parent_daily_sha256'] != parent['sha256']
            or m['input_history_sha256'] != p['input_history_sha256']
            or m['data_cutoff'] != p['data_cutoff'] or m['forecast']['issue'] != issue
            or m['forecast']['data_cutoff'] != p['data_cutoff']
            or m['operational_cutoff'] != p['operational_cutoff']
            or (m['forecast'].get('training_cutoff') and m['forecast']['training_cutoff'] > p['data_cutoff'])):
        raise ValueError('11号试验的父档案、模型来源或历史截止不一致')
    draw = next((r for r in records if r.issue == issue), None)
    proof = _proof(parent_path, p, records, draw)
    model_proof = _proof(model_path, m, records, draw)
    return parent, models, proof, model_proof


def publish(data, *, clock=lambda: datetime.now(timezone.utc)):
    # Existing signed research automation controls whether this additional monitor runs.
    config = data / 'research-trials.json'
    if not config.exists() or json.loads(config.read_text()).get('enabled') is not True:
        return {'status': 'unconfigured', 'research_only': True}
    from scripts.freeze_ticket_trial import publication_stamp
    records = load_from_csv(data / 'kl8_history.csv'); now = clock().astimezone(CHINA)
    token = verify_timestamp(config)
    if not token or aware_time(token['signed_at']) > now:
        raise ValueError('11号试验须沿用已签署生效的研究配置')
    if not records or records[-1].draw_date != now.date() - timedelta(days=1):
        return {'status': 'waiting_for_history', 'research_only': True}
    issue = f'{int(records[-1].issue)+1:07d}'
    base = {'issue': issue, 'research_only': True, 'default_replacement_allowed': False}
    if not (data / f'research_runs/number-model-trial-v1/{issue}.json').exists():
        return {**base, 'status': 'waiting_for_models'}
    parent, models, parent_proof, model_proof = inputs(data, issue, records, source_hashes())
    p = parent['payload']; cutoff = aware_time(p['operational_cutoff'])
    if not parent_proof['timing_eligible'] or not model_proof['timing_eligible']:
        raise ValueError('11号试验的原始排名没有及时、有效的事前签署')
    root = directory(data); root.mkdir(parents=True, exist_ok=True)
    with registry_lock(root):
        protocol_path, path = root / 'protocol.json', root / (issue + '.json')
        if path.exists():
            report = review(data, 1)
            period = next((r for r in report['periods'] if r['issue'] == issue), None)
            if period and period['timing_eligible']:
                return {**base, 'status': 'already_frozen', 'verified_rows': len(period['rows'])}
        current = clock().astimezone(CHINA)
        if current < now or current >= cutoff or p['expected_draw_date'] != current.date().isoformat():
            return {**base, 'status': 'missed_cutoff'}
        if protocol_path.exists():
            protocol = read_checked(protocol_path)
            if protocol['payload']['policy'] != POLICY or protocol['payload']['source'] != source_hashes():
                raise ValueError('11号试验实现或规则已变化，须建立新版本，不可覆盖旧试验')
        else:
            protocol = write_new(protocol_path, {'policy': POLICY, 'source': source_hashes(),
                'published_at': current.isoformat(), 'operational_cutoff': p['operational_cutoff'],
                'first_issue': issue, 'research_only': True})
        protocol_cutoff = aware_time(protocol['payload']['operational_cutoff'])
        prior_proof = publication_evidence(protocol_path, protocol['payload']['published_at'],
                                           protocol['payload']['operational_cutoff'])
        if not prior_proof['publication_order_verified']:
            if clock().astimezone(CHINA) >= protocol_cutoff:
                raise ValueError('11号协议未及时签署，协议截止后禁止补签')
            publication_stamp(protocol_path, aware_time(protocol['payload']['published_at']), protocol_cutoff)
        sealed = candidates(parent, models)
        published = clock().astimezone(CHINA)
        protocol_evidence = publication_evidence(protocol_path, protocol['payload']['published_at'],
                                                 protocol['payload']['operational_cutoff'])
        if (published < current or published >= cutoff or not protocol_evidence['publication_order_verified']
                or aware_time(protocol_evidence['timestamp']['signed_at']) > published
                or history_digest(load_from_csv(data / 'kl8_history.csv')) != p['input_history_sha256']):
            raise ValueError('11号试验计算期间截止、历史变化或协议签署顺序无效')
        if path.exists():
            # Retry only the signature of the original bytes before the deadline.
            existing = read_checked(path)
            if (existing['payload']['protocol_sha256'] != protocol['sha256']
                    or existing['payload']['parent_daily_sha256'] != parent['sha256']
                    or existing['payload']['model_sha256'] != models['sha256']
                    or existing['payload']['candidates'] != sealed):
                raise ValueError('既有11号试验来源不同，禁止覆盖')
        else:
            write_new(path, {'schema_version': 1, 'kind': 'pool11_prospective_trial', 'issue': issue,
                'published_at': published.isoformat(), 'operational_cutoff': p['operational_cutoff'],
                'expected_draw_date': p['expected_draw_date'], 'known_outcome_at_generation': False,
                'data_cutoff': p['data_cutoff'], 'input_history_sha256': p['input_history_sha256'],
                'protocol_sha256': protocol['sha256'], 'parent_daily_sha256': parent['sha256'],
                'model_sha256': models['sha256'], 'candidates': sealed, 'research_only': True,
                'default_replacement_allowed': False})
        payload = read_checked(path)['payload']
        if clock().astimezone(CHINA) >= cutoff:
            return {**base, 'status': 'missed_cutoff'}
        publication_stamp(path, aware_time(payload['published_at']), cutoff)
        period = next(r for r in review(data, 1)['periods'] if r['issue'] == issue)
        if not period['timing_eligible']:
            raise ValueError('11号试验发布后未通过签署与来源校验')
        return {**base, 'status': 'frozen', 'verified_rows': len(period['rows'])}


def review(data, limit=30):
    if type(limit) is not int or not 1 <= limit <= 120:
        raise ValueError('11号试验窗口须为1～120期')
    root = directory(data); protocol_path = root / 'protocol.json'
    if not protocol_path.exists():
        return {'available': False, 'periods': [], 'summaries': [], 'default_replacement_allowed': False}
    protocol = read_checked(protocol_path); policy = protocol['payload']
    if policy['policy'] != POLICY:
        raise ValueError('11号试验协议版本不一致')
    protocol_proof = publication_evidence(protocol_path, policy['published_at'], policy['operational_cutoff'])
    records = load_from_csv(data / 'kl8_history.csv'); draws = {r.issue: r for r in records}; periods = []
    files = sorted((p for p in root.glob('*.json') if re.fullmatch(r'\d{7}', p.stem)), reverse=True)[:limit]
    for path in files:
        envelope = read_checked(path); p = envelope['payload']; issue = path.stem
        parent, models, parent_proof, model_proof = inputs(data, issue, records, policy['source'])
        if (p.get('kind') != 'pool11_prospective_trial' or p['issue'] != issue or p.get('research_only') is not True
                or p.get('known_outcome_at_generation') is not False or p.get('default_replacement_allowed') is not False
                or p['protocol_sha256'] != protocol['sha256'] or p['parent_daily_sha256'] != parent['sha256']
                or p['model_sha256'] != models['sha256'] or p['candidates'] != candidates(parent, models)
                or p['data_cutoff'] != parent['payload']['data_cutoff']
                or p['operational_cutoff'] != parent['payload']['operational_cutoff']
                or p['expected_draw_date'] != parent['payload']['expected_draw_date']):
            raise ValueError('11号试验的原始票组或来源不一致')
        draw = draws.get(issue); proof = _proof(path, p, records, draw)
        reasons = list(dict.fromkeys(proof['exclusion_reasons'] + parent_proof['exclusion_reasons'] + model_proof['exclusion_reasons']))
        if (not protocol_proof['publication_order_verified'] or issue < policy['first_issue']
                or (protocol_proof['timestamp'] and aware_time(protocol_proof['timestamp']['signed_at']) > aware_time(p['published_at']))):
            reasons.append('11号试验协议缺少发布前的有效签署')
        rows = []; official = load_official_prizes(data, issue, draw)
        for row in p['candidates']:
            detail = review_tickets(row['tickets'], draw.numbers if draw else None, issue=issue, official=official)
            summary = detail['summary']
            if summary['coverage_count'] != 11 or summary['cost'] != 22 or summary['bets'] != 11:
                raise ValueError('11号试验的号码数或预算不一致')
            pool = set(row['pool_numbers'])
            rows.append({**row, 'summary': summary, 'pool_hits': summary['covered_winner_count'],
                'covered_winners': summary['covered_winners'],
                'missed_winners': None if draw is None else sorted(draw.numbers - pool),
                'pool': {'id': digest({'issue': issue, 'source': envelope['sha256'], 'key': row['key']}),
                    'label': issue + ' · 11号试验 · ' + row['label'], 'numbers': row['pool_numbers'],
                    'source': {'kind': 'research_trial', 'issue': issue, 'archive': 'pool11:' + issue,
                               'strategy': row['key'], 'sha256': envelope['sha256'], 'captured_at': p['published_at']}}})
        periods.append({'issue': issue, 'status': 'pending' if draw is None else 'settled',
            'timing_eligible': not reasons, 'eligible': draw is not None and not reasons,
            'exclusion_reasons': reasons, 'published_at': p['published_at'], 'proof': proof,
            'source_sha256': envelope['sha256'], 'raw_file': '/api/recommendations/pool11-trial/files/' + path.name,
            'rows': rows})
    eligible = [r for r in periods if r['eligible']]; summaries = []
    for key in POLICY['candidates']:
        pairs = [(next(r for r in p['rows'] if r['key'] == key), next(r for r in p['rows'] if r['key'] == 'original')) for p in eligible]
        complete = [r for r, _ in pairs if r['summary']['prize_complete']]
        summaries.append({'key': key, 'periods': len(pairs), 'issues': [p['issue'] for p in eligible],
            'mean_hits': sum(r['pool_hits'] for r, _ in pairs)/len(pairs) if pairs else None,
            'mean_hit_delta': sum(r['pool_hits']-base['pool_hits'] for r, base in pairs)/len(pairs) if pairs else None,
            'prize_complete_periods': len(complete), 'break_even_periods': sum(r['summary']['break_even'] for r in complete),
            'net_profit': sum(r['summary']['net_profit'] for r in complete) if pairs and len(complete) == len(pairs) else None})
    report = {'available': True, 'schema_version': 1, 'policy': POLICY, 'periods': periods, 'summaries': summaries,
        'eligible_periods': len(eligible), 'pending_periods': sum(p['status'] == 'pending' for p in periods),
        'protocol_sha256': protocol['sha256'], 'protocol_file': '/api/recommendations/pool11-trial/files/protocol.json',
        'inference': None, 'default_replacement_allowed': False,
        'note': '六个固定候选均为11号、11注选十、22元；统一8＋1＋1＋1组票。只统计本协议之后实际签署的共同期，'
                '不补算旧期，不将40号成绩当成11号成绩。待开奖及未通过校验的记录不计0分；等分来源单独标记。'
                '至少积累60个实际已开奖共同期再评估，当前仅作描述，不按短期冠军改默认，也不表示已购票。'
                '期号及日期沿用日档案推算，不属于正式预注册确认。'}
    return {**report, 'content_sha256': digest(report)}
