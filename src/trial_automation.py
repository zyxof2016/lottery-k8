"""Continue the fixed, signed research candidates without selecting recent winners."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.fetcher import data_quality, load_from_csv
from src.prospective_review import prospective_review
from src.recommendations import CHINA
from src.research.audit import aware_time, read_checked, registry_lock
from src.research.timestamp import verify_timestamp

SOURCES = ('src/number_predictor.py', 'src/research/number_accuracy.py', 'src/ticket_objective.py',
           'scripts/freeze_number_trial.py', 'scripts/freeze_ticket_trial.py')
PROJECT = Path(__file__).resolve().parents[1]


def _study(data, spec):
    path = (data / spec['file']).resolve()
    if not path.is_relative_to((data / 'research_runs').resolve()):
        raise ValueError('研究报告须位于data/research_runs')
    envelope = read_checked(path)
    if envelope['sha256'] != spec['sha256'] or not verify_timestamp(path):
        raise ValueError('研究报告摘要或独立签署与冻结配置不一致')
    return path, envelope['payload']


def trial_tick(data, *, clock=lambda: datetime.now(timezone.utc)):
    config_path = data / 'research-trials.json'
    if not config_path.exists():
        return {'status': 'unconfigured', 'research_only': True}
    config = json.loads(config_path.read_text())
    if config.get('enabled') is False:
        return {'status': 'disabled', 'research_only': True}
    if config.get('schema_version') != 1 or config.get('enabled') is not True:
        raise ValueError('研究自动冻结配置无效')
    now = clock().astimezone(CHINA)
    stamp = verify_timestamp(config_path)
    if not stamp or aware_time(stamp['signed_at']) > now:
        raise ValueError('研究自动冻结配置缺少已生效的独立签署')
    if set(config.get('source', {})) != set(SOURCES):
        raise ValueError('研究自动冻结配置须固定全部候选及发布实现')
    for name in SOURCES:
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != config['source'][name]:
            raise ValueError('研究候选或发布实现发生变化，拒绝沿用旧试验配置：' + name)
    number_study, number_payload = _study(data, config['number_study'])
    _, allocation_payload = _study(data, config['allocation_study'])
    for name in SOURCES[:2]:
        if number_payload['source'].get(name) != config['source'][name]:
            raise ValueError('选号候选与原研究实现不一致')
    if allocation_payload['source'].get(SOURCES[2]) != config['source'][SOURCES[2]]:
        raise ValueError('构票候选与原研究实现不一致')
    records = load_from_csv(data / 'kl8_history.csv')
    if not records:
        return {'status': 'waiting_for_history', 'research_only': True}
    quality = data_quality(records)
    if (records[-1].draw_date != now.date() - timedelta(days=1)
            or quality['missing_issues'] or records[-1].issue[:4] != str(now.year)):
        return {'status': 'waiting_for_history', 'research_only': True}
    issue = f'{int(records[-1].issue)+1:07d}'
    base = {'issue': issue, 'research_only': True, 'default_replacement_allowed': False}
    parent = data / f'recommendations/daily/{issue}.json'
    if not parent.exists():
        return {**base, 'status': 'waiting_for_daily'}
    parent_envelope = read_checked(parent)
    if parent_envelope['payload'].get('settings', {}).get('research') != number_payload.get('config'):
        raise ValueError('每日研究参数与原封存研究不一致，拒绝沿用旧试验配置')
    cutoff = aware_time(parent_envelope['payload']['operational_cutoff'])
    directory = data / 'research_runs'
    directory.mkdir(parents=True, exist_ok=True)
    # Separate from recommendations/.publish.lock, which the publishers take.
    # Retries and overlapping manual/timer invocations share this outer lock.
    with registry_lock(directory):
        model_path = directory / f'number-model-trial-v1/{issue}.json'
        allocation_path = directory / f'ticket-objective-trial-v1/{issue}.json'
        if model_path.exists() and allocation_path.exists():
            model = read_checked(model_path)['payload']
            allocation = read_checked(allocation_path)['payload']
            if (model['parent_daily_sha256'] != parent_envelope['sha256']
                    or model['source_study_sha256'] != config['number_study']['sha256']
                    or model.get('candidate_source') != {n: config['source'][n] for n in SOURCES[:2]}
                    or allocation['parent_daily_sha256'] != parent_envelope['sha256']
                    or allocation['historical_study_sha256'] != config['allocation_study']['sha256']):
                raise ValueError('既有研究试验与固定来源不一致，禁止覆盖')
            period = next((p for p in prospective_review(data, 1)['periods'] if p['issue'] == issue), None)
            if period and len(period['rows']) == 18 and all(r['timing_eligible'] for r in period['rows']):
                for row in period['rows']:
                    if row['family'] == 'allocation':
                        raw = read_checked(data / row['source_file'])['payload']
                        if raw['plan']['pool_metadata']['allocation_source_sha256'] != config['source'][SOURCES[2]]:
                            raise ValueError('既有构票试验与固定实现不一致')
                return {**base, 'status': 'already_frozen', 'verified_rows': 18}
        # Read the clock again after acquiring the lock; waiting cannot extend a deadline.
        if clock().astimezone(CHINA) >= cutoff:
            return {**base, 'status': 'missed_cutoff', 'message': '研究试验未完整及时签署，截止后禁止补发或补签'}
        from scripts.freeze_number_trial import publish as publish_models
        from scripts.freeze_ticket_trial import publish as publish_allocations
        results, failed = {}, []
        for family, publish in (
            ('number_models', lambda: publish_models(data, number_study, clock=clock)),
            ('allocations', lambda: publish_allocations(data, (PROJECT / SOURCES[2]).read_text(),
                                                       config['allocation_study']['sha256'], clock=clock)),
        ):
            try:
                result = publish()
                results[family] = {'issue': result['issue'], 'status': result.get('status', 'frozen')}
            except Exception as exc:
                failed.append({'family': family, 'error': str(exc)[:500]})
        if failed:
            return {**base, 'status': 'partial' if results else 'failed', 'results': results, 'failed': failed}
        period = next((p for p in prospective_review(data, 1)['periods'] if p['issue'] == issue), None)
        if not period or len(period['rows']) != 18 or not all(r['timing_eligible'] for r in period['rows']):
            raise ValueError('研究发布完成后未通过完整票组及签署纳入校验')
        return {**base, 'status': 'frozen', 'verified_rows': 18, 'results': results}
