"""Read-only follow-up of actual pre-draw research publications.

No historical forecasts are reconstructed, no missing trial is scored zero,
and the monitor cannot promote a model or write a recommendation.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from src.fetcher import load_from_csv
from src.prizes import load_official_prizes
from src.recommendations import CHINA, review_tickets
from src.research.audit import aware_time, digest, history_digest, read_checked
from src.research.timestamp import publication_evidence, verify_timestamp
from src.ticket_objective import allocate
from src.trial_diagnostics import score_evidence, stability_summary
from src.trial_replacement import replacement_diagnostics, replacement_summaries

MODELS = {'marginal_eb': '边际收缩模型', 'pooled_logistic': '多窗口逻辑回归',
          'transition_ridge': '转移岭回归'}
ALLOCATIONS = {'rank_blocks': '排名分段', 'round_robin': '逐号轮转',
               'top_heavy': '前十集中＋余号分散'}
SIZES = (20, 30, 40)


def trial_files(data):
    root = data / 'research_runs'
    files = list((root / 'number-model-trial-v1').glob('*.json'))
    # This original, signed one-issue trial predates the canonical directory.
    files += list(root.glob('review-*/models*-prospective-trial.json'))
    return sorted(set(files))


def _proof(path, payload, records, draw):
    proof = publication_evidence(path, payload['published_at'], payload.get('operational_cutoff'))
    reasons = []
    issue, cutoff = payload['issue'], payload.get('data_cutoff')
    if not re.fullmatch(r'\d{7}', issue):
        raise ValueError('试验期号无效')
    prefix = [r for r in records if cutoff and r.issue <= cutoff]
    if not prefix or prefix[-1].issue != cutoff or cutoff >= issue:
        reasons.append('输入截止不早于预测期或缺少历史')
    if history_digest(prefix) != payload['input_history_sha256']:
        reasons.append('输入历史前缀不一致')
    if payload.get('known_outcome_at_generation', False):
        reasons.append('生成时已知开奖结果')
    if not proof['publication_order_verified']:
        reasons.append('缺少发布后、操作截止前的独立签署')
    expected = payload.get('expected_draw_date') or aware_time(payload['published_at']).astimezone(CHINA).date().isoformat()
    if draw and expected != draw.draw_date.isoformat():
        reasons.append('发布对应日期与实际开奖日期不一致')
    return {**proof, 'exclusion_reasons': reasons, 'timing_eligible': not reasons,
            'eligible': draw is not None and not reasons,
            'status': 'excluded' if reasons else 'settled' if draw else 'pending'}


def _ranking(values):
    if (not isinstance(values, list) or len(values) != 80 or
            any(type(n) is not int for n in values) or set(values) != set(range(1, 81))):
        raise ValueError('试验必须保留完整的80号冻结排名')
    return values


def _tickets(tickets, ranking, size):
    flat = [n for ticket in tickets for n in ticket]
    if (len(tickets) != size // 10 or any(len(t) != 10 for t in tickets)
            or len(flat) != size or len(set(flat)) != size or set(flat) != set(ranking[:size])):
        raise ValueError('试验票组与冻结排名、号码数或曝光次数不一致')


def _row(data, path, envelope, key, label, family, tickets, size, ranking, proof, draw, official, archive=None, probabilities=None):
    detail = review_tickets(tickets, draw.numbers if draw else None, issue=envelope['payload'].get('issue') or envelope['payload']['forecast']['issue'], official=official)
    summary = detail['summary']
    issue = draw.issue if draw else envelope['payload'].get('issue') or envelope['payload']['forecast']['issue']
    selected = set(summary['unique_numbers'])
    evidence, scores = score_evidence(probabilities, ranking, size) if family == 'number_model' else ({}, {})
    rows = [{'number': n, 'rank': i + 1, 'selected': n in selected,
             'exposure': sum(n in t for t in tickets), 'draw_hit': None if draw is None else n in draw.numbers,
             'reason': f'冻结排名第{i+1}名，' + ('进入票组' if n in selected else f'未进入前{size}号')}
            for i, n in enumerate(ranking)]
    for row in rows:
        if row['number'] in scores:
            row.update(scores[row['number']])
            row['reason'] += (f"；原冻结边际估计{row['score_estimate']:.8f}，同分组共{row['score_tie_count']}个号码。"
                              + ('80号等分，名次来自原冻结同分破局，不表示估计更高。' if evidence['flat'] else
                                 '同分沿用原冻结破局顺序。' if row['score_tie_count'] > 1 else '')
                              + '估计未经概率校准。')
    return {'key': key, 'label': label, 'family': family, 'issue': issue, 'size': size,
        'archive': archive, 'source_file': str(path.relative_to(data)), 'source_sha256': envelope['sha256'],
        'raw_file': '/api/recommendations/files/' + str(path.relative_to(data / 'recommendations')) if archive else
                    '/api/recommendations/prospective-review/files/' + envelope['sha256'],
        'published_at': envelope['payload']['published_at'], **proof,
        'summary': summary, 'tickets': detail['tickets'], 'ranked_numbers': rows,
        **({'score_evidence': evidence} if family == 'number_model' else {}),
        'missed_winner_ranks': [r for r in rows if r['draw_hit'] and not r['selected']],
        'pool': {'id': digest({'issue': issue, 'source': envelope['sha256'], 'key': key}),
            'label': issue + ' · ' + label + f' · {size}号', 'numbers': summary['unique_numbers'],
            'source': {'kind': 'research_trial', 'issue': issue, 'archive': archive or 'research:' + envelope['sha256'],
                'strategy': label, 'sha256': envelope['sha256'], 'captured_at': envelope['payload']['published_at']}}}


def prospective_review(data, limit=30):
    if type(limit) is not int or not 1 <= limit <= 120:
        raise ValueError('研究试验复盘窗口须为1～120期')
    records = load_from_csv(data / 'kl8_history.csv')
    draws = {r.issue: r for r in records}
    entries = defaultdict(lambda: {'allocation': [], 'models': []})
    for path in sorted((data / 'research_runs/ticket-objective-trial-v1').glob('*.json')):
        if not re.fullmatch(r'\d{7}', path.stem):
            continue
        e = read_checked(path)
        if e['payload']['issue'] != path.stem:
            raise ValueError('试验清单期号与文件名不一致')
        entries[path.stem]['allocation'].append((path, e))
    seen = {}
    for path in trial_files(data):
        e = read_checked(path); p = e['payload']; issue = p['forecast']['issue']
        if p.get('kind') != 'prospective_research_forecasts' or p.get('research_only') is not True:
            raise ValueError('不是原始事前研究预测')
        if not re.fullmatch(r'\d{7}', issue):
            raise ValueError('事前研究期号无效')
        if path.parent.name == 'number-model-trial-v1' and path.stem != issue:
            raise ValueError('模型试验期号与文件名不一致')
        if issue in seen:
            if seen[issue] != e['sha256']:
                raise ValueError('同一期存在冲突的模型试验，不能按结果选择')
            continue
        seen[issue] = e['sha256']; entries[issue]['models'].append((path, e))
    periods = []
    for issue in sorted(entries, reverse=True)[:limit]:
        draw = draws.get(issue); official = load_official_prizes(data, issue, draw)
        parent_path = data / f'recommendations/daily/{issue}.json'
        parent = read_checked(parent_path); p = parent['payload']
        if p['issue'] != issue or p['kind'] != 'daily':
            raise ValueError('试验父档案无效')
        parent_proof = _proof(parent_path, p, records, draw)
        ranking = _ranking(p['forecast']['variants']['fusion_adaptive']['fusion_ranking'])
        rows = []
        for size in SIZES:
            for kind, label in [('model', '原冻结融合'), ('uniform', '原冻结均匀对照')]:
                strategy = f'efficiency:{kind}:{size//10}'
                if strategy not in p.get('efficiency', {}):
                    continue
                plan = p['efficiency'][strategy]
                order = _ranking(plan.get('ranking', ranking))
                _tickets(plan['tickets'], order, size)
                rows.append(_row(data, parent_path, parent, f'{kind}:{size}', label, 'baseline',
                    plan['tickets'], size, order, parent_proof, draw, official, 'daily'))
        for manifest_path, manifest in entries[issue]['allocation']:
            m = manifest['payload']
            if m['parent_daily_sha256'] != parent['sha256'] or not m.get('research_only'):
                raise ValueError('构票试验父档案不一致')
            manifest_stamp = verify_timestamp(manifest_path)
            methods = set()
            for item in m['archives']:
                identity = item['archive_id']
                if not re.fullmatch(r'[a-f0-9]{32}', identity):
                    raise ValueError('试验档案标识无效')
                path = data / f'recommendations/interactive/{issue}/{identity}.json'
                e = read_checked(path); payload = e['payload']; plan = payload['plan']; meta = plan['pool_metadata']
                method = meta['allocation_method']
                if (method not in ALLOCATIONS or method in methods or item['sha256'] != e['sha256']
                        or payload['issue'] != issue or meta['parent_daily_sha256'] != parent['sha256']
                        or payload['data_cutoff'] != p['data_cutoff']
                        or payload['input_history_sha256'] != p['input_history_sha256']
                        or _ranking(meta['ranking']) != ranking or not meta.get('research_only')
                        or hashlib.sha256(meta['allocation_source_code'].encode()).hexdigest() != meta['allocation_source_sha256']
                        or plan['tickets'] != allocate(ranking[:40], method)):
                    raise ValueError('构票试验的身份、排名或来源不一致')
                methods.add(method); _tickets(plan['tickets'], ranking, 40)
                proof = _proof(path, payload, records, draw)
                reasons = list(dict.fromkeys(proof['exclusion_reasons'] + parent_proof['exclusion_reasons']))
                if not manifest_stamp or aware_time(manifest_stamp['signed_at']) >= aware_time(m['operational_cutoff']):
                    reasons.append('试验清单缺少操作截止前的独立签署')
                proof.update(exclusion_reasons=reasons, timing_eligible=not reasons,
                    eligible=draw is not None and not reasons, status='excluded' if reasons else 'settled' if draw else 'pending')
                rows.append(_row(data, path, e, 'allocation:' + method, ALLOCATIONS[method], 'allocation',
                    plan['tickets'], 40, ranking, proof, draw, official, 'interactive:' + identity))
            if methods != set(ALLOCATIONS):
                raise ValueError('构票试验清单缺少预先固定的候选')
        for path, e in entries[issue]['models']:
            f = e['payload']; forecast = f['forecast']
            if (f['parent_daily_sha256'] != parent['sha256'] or f['input_history_sha256'] != p['input_history_sha256']
                    or forecast['data_cutoff'] != p['data_cutoff'] or set(forecast['models']) != set(MODELS)
                    or (forecast.get('training_cutoff') and forecast['training_cutoff'] > forecast['data_cutoff'])):
                raise ValueError('模型预测的父档案、截止期或候选集合不一致')
            proof = _proof(path, {**f, 'issue': issue, 'data_cutoff': forecast['data_cutoff']}, records, draw)
            reasons = list(dict.fromkeys(proof['exclusion_reasons'] + parent_proof['exclusion_reasons']))
            proof.update(exclusion_reasons=reasons, timing_eligible=not reasons,
                eligible=draw is not None and not reasons, status='excluded' if reasons else 'settled' if draw else 'pending')
            for model, label in MODELS.items():
                order = _ranking(forecast['models'][model]['ranking'])
                for size in SIZES:
                    tickets = f['tickets'][model][str(size)]; _tickets(tickets, order, size)
                    rows.append(_row(data, path, e, f'number:{model}:{size}', label, 'number_model',
                        tickets, size, order, proof, draw, official,
                        probabilities=forecast['models'][model].get('probabilities')))
        replacements, overlap = replacement_diagnostics(rows, draw.numbers if draw else None)
        periods.append({'issue': issue, 'draw_date': draw.draw_date.isoformat() if draw else None,
            'draw_numbers': draw.sorted_numbers() if draw else None, 'status': 'settled' if draw else 'pending',
            'rows': rows, 'replacements': replacements, 'source_overlap': overlap})
    groups = defaultdict(list)
    for period in periods:
        for row in period['rows']:
            if row['eligible']:
                groups[row['key']].append(row)
    summaries = []
    for key, rows in groups.items():
        complete = all(r['summary']['prize_complete'] for r in rows)
        summaries.append({'key': key, 'label': rows[0]['label'], 'size': rows[0]['size'], 'periods': len(rows),
            'issues': [r['issue'] for r in rows], 'mean_hits': sum(r['summary']['covered_winner_count'] for r in rows)/len(rows),
            'total_cost': sum(r['summary']['cost'] for r in rows),
            'total_prize': sum(r['summary']['total_prize'] for r in rows) if complete else None,
            'net_profit': sum(r['summary']['net_profit'] for r in rows) if complete else None})
    pairs = defaultdict(list)
    for period in periods:
        eligible = {row['key']: row for row in period['rows'] if row['eligible']}
        for key, row in eligible.items():
            if row['family'] == 'baseline':
                continue
            for ref in ('model', 'uniform'):
                base = eligible.get(f'{ref}:{row["size"]}')
                if base is not None:
                    a, b = row['summary'], base['summary']
                    pairs[(key, ref)].append({'issue': row['issue'],
                        'hit_delta': a['covered_winner_count'] - b['covered_winner_count'],
                        'net_delta': a['net_profit'] - b['net_profit'] if a['prize_complete'] and b['prize_complete'] else None})
    comparisons = [{'key': key, 'reference': ref, 'periods': len(rows), 'issues': [r['issue'] for r in rows],
        'mean_hit_delta': sum(r['hit_delta'] for r in rows)/len(rows),
        'complete_net_delta': sum(r['net_delta'] for r in rows if r['net_delta'] is not None)
                              if any(r['net_delta'] is not None for r in rows) else None,
        'prize_complete_pairs': sum(r['net_delta'] is not None for r in rows)}
        for (key, ref), rows in pairs.items()]
    status_file = data / 'research-trials-status.json'
    try:
        automation = json.loads(status_file.read_text()) if status_file.exists() else {'status': 'unconfigured'}
        if not isinstance(automation, dict):
            raise ValueError('status must be an object')
    except (OSError, ValueError):
        automation = {'status': 'unavailable', 'error': '无法读取自动冻结状态；原始研究试验仍独立校验'}
    report = {'schema_version': 1, 'available': bool(periods), 'periods': periods, 'summaries': summaries,
        'comparisons': comparisons,
        'stability': [stability_summary(key, rows) for key, rows in groups.items()],
        'replacement_summaries': replacement_summaries(periods),
        'replacement_diagnostic_version': 1,
        'score_explanation_version': 1,
        'automation': automation,
        'scope': 'actual_signed_research_trials_descriptive_not_confirmation', 'inference': None,
        'default_replacement_allowed': False,
        'note': '只读取实际事前封存的研究票组，不重算历史预测。待开奖、缺档、签署或历史前缀未通过校验的记录不计入均值。'
                '同一号码池的构票对照与不同选号模型分开看；只比较相同号码数与成本。单期表现不能证明中奖率提高，不自动切换默认。'}
    # The monitor's periodic check time is operational metadata, not trial evidence.
    content = {k: v for k, v in report.items() if k != 'automation'}
    return {**report, 'content_sha256': digest(content)}
