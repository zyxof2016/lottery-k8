"""Seal the same three studied candidates for an unknown next draw only."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.freeze_ticket_trial import publication_stamp
from src.efficiency import partition_cover
from src.fetcher import load_from_csv
from src.recommendations import CHINA
from src.research.audit import aware_time, history_digest, read_checked, write_new
from src.research.config import ResearchConfig
from src.research.number_accuracy import number_candidates_next
from src.research.timestamp import publication_evidence, verify_timestamp


def publish(data, study, *, clock=lambda: datetime.now(timezone.utc), dry_run=False):
    records = load_from_csv(data / 'kl8_history.csv')
    issue = f'{int(records[-1].issue)+1:07d}'
    parent_path = data / f'recommendations/daily/{issue}.json'
    parent = read_checked(parent_path); p = parent['payload']
    now = clock().astimezone(CHINA); cutoff = aware_time(p['operational_cutoff'])
    if (p['issue'] != issue or p['data_cutoff'] != records[-1].issue
            or p['input_history_sha256'] != history_digest(records)
            or p['expected_draw_date'] != now.date().isoformat() or now >= cutoff):
        raise ValueError('仅可在未知下一期对应日期、操作截止前冻结研究模型')
    if not publication_evidence(parent_path, p['published_at'], p['operational_cutoff'])['publication_order_verified']:
        raise ValueError('父每日档案缺少及时、顺序可核对的独立签署')
    source = read_checked(study)
    if not verify_timestamp(study):
        raise ValueError('原研究报告缺少独立签署')
    root = Path(__file__).resolve().parents[1]
    files = ('src/number_predictor.py', 'src/research/number_accuracy.py')
    code = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in files}
    if any(source['payload']['source'].get(n) != sha for n, sha in code.items()):
        raise ValueError('候选实现与原封存研究不一致，不能沿用原试验版本')
    path = data / f'research_runs/number-model-trial-v1/{issue}.json'
    if path.exists():
        existing = read_checked(path)
        if (existing['payload']['parent_daily_sha256'] != parent['sha256']
                or existing['payload']['source_study_sha256'] != source['sha256']
                or existing['payload'].get('candidate_source') != code):
            raise ValueError('既有试验来源不同，禁止覆盖')
        if not dry_run:
            publication_stamp(path, aware_time(existing['payload']['published_at']), cutoff)
        return {'status': 'already_frozen', 'issue': issue, 'sha256': existing['sha256']}
    forecast = number_candidates_next(records, issue, ResearchConfig(**p['settings']['research']))
    tickets = {name: {str(k): partition_cover(model['ranking'][:k]) for k in (20, 30, 40)}
               for name, model in forecast['models'].items()}
    published = clock().astimezone(CHINA)
    if published < now or published >= cutoff or history_digest(load_from_csv(data / 'kl8_history.csv')) != p['input_history_sha256']:
        raise ValueError('计算期间到达截止、时钟倒退或输入历史已变化')
    payload = {'schema_version': 1, 'kind': 'prospective_research_forecasts', 'issue': issue,
        'published_at': published.isoformat(), 'operational_cutoff': p['operational_cutoff'],
        'known_outcome_at_generation': False, 'schedule_verified': False, 'research_only': True,
        'scope': 'operational_prospective_trial_not_preregistered_confirmation',
        'input_history_sha256': p['input_history_sha256'], 'data_cutoff': p['data_cutoff'],
        'parent_daily_sha256': parent['sha256'], 'source_study_sha256': source['sha256'],
        'candidate_source': code, 'forecast': forecast, 'tickets': tickets,
        'default_replacement_allowed': False,
        'note': '固定候选与原研究参数一致。实际事前研究票组，不替换默认、不表示已购票；单期结果不能证明提高中奖率。'}
    if dry_run:
        return {'status': 'preview', 'payload': payload}
    envelope = write_new(path, payload)
    path.chmod(0o644)
    token, supplemental = publication_stamp(path, aware_time(payload['published_at']), cutoff)
    path.with_suffix('.json.tsr').chmod(0o644)
    if supplemental:
        supplemental.chmod(0o644)
    return {'status': 'frozen', 'issue': issue, 'sha256': envelope['sha256'], 'timestamp': token}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish(args.data, args.study, dry_run=not args.publish), ensure_ascii=False))


if __name__ == '__main__':
    main()
