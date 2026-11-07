"""Validate input history and the narrowly identified legacy historical-trial bug."""
from zoneinfo import ZoneInfo

from src.research.audit import aware_time, history_digest


def validate_archive_history(payload, records, *, prefixes=None):
    cutoff = payload.get('data_cutoff')
    past = [r for r in records if cutoff and r.issue <= cutoff]
    prefixes = {} if prefixes is None else prefixes
    if cutoff not in prefixes:
        prefixes[cutoff] = history_digest(past)
    expected = prefixes[cutoff]
    if payload['input_history_sha256'] == expected:
        return None

    # Old interactive historical model plans stored the full available cache's
    # digest, while their model metadata correctly recorded the earlier input.
    # Verify BOTH histories; never relax daily or pre-draw archive validation.
    meta = payload.get('plan', {}).get('pool_metadata', {})
    legacy = (payload.get('kind') == 'interactive'
              and payload.get('known_outcome_at_generation') is True
              and 'cache_data_cutoff' not in payload
              and bool(past) and cutoff < payload['issue']
              and meta.get('data_cutoff') == cutoff
              and meta.get('history_sha256') == expected
              and meta.get('history_count') == len(past)
              and meta.get('objective') in ('coverage_efficiency', 'compact_pool_draw_recall'))
    if legacy:
        published = aware_time(payload['published_at']).astimezone(ZoneInfo('Asia/Shanghai')).date()
        for i in range(len(past), len(records)):
            record = records[i]
            if record.draw_date > published:
                break
            if record.issue < payload['issue']:
                continue
            if record.issue not in prefixes:
                prefixes[record.issue] = history_digest(records[:i+1])
            if prefixes[record.issue] == payload['input_history_sha256']:
                return {'status': 'legacy_historical_cache_digest_verified',
                        'input_data_cutoff': cutoff, 'input_history_count': len(past),
                        'input_history_sha256': expected, 'cache_data_cutoff': record.issue,
                        'cache_history_count': i+1, 'cache_history_sha256': payload['input_history_sha256'],
                        'original_archive_unchanged': True, 'pre_draw_evidence': False,
                        'note': '这份历史试算的旧版留档将当时全部缓存的摘要写入了输入摘要。'
                                '已分别核对模型输入前缀和当时缓存，原始档案未改写；仍属已知开奖后的历史试算。'}
    raise ValueError('推荐使用的历史前缀已变化，复盘暂不可用')
