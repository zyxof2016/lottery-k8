"""Explicit scope for the bounded, read-only prospective review window."""
from src.research.audit import digest


def review_window(report, calibration, limit):
    if type(limit) is not int or not 1 <= limit <= 120:
        raise ValueError('研究复盘窗口须为1～120个发布期')
    periods = report['periods']
    issues = sorted(p['issue'] for p in periods)
    if len(issues) != len(set(issues)) or len(issues) > limit:
        raise ValueError('原发布期重复或超出所选窗口')
    if any(p['status'] not in ('pending', 'settled') for p in periods):
        raise ValueError('原发布期状态无效')
    if calibration['prospective_content_sha256'] != report['content_sha256']:
        raise ValueError('窗口与评分审计来自不同报告')
    common = sorted(calibration['common_issues'])
    settled = {p['issue'] for p in periods if p['status'] == 'settled'}
    if (len(common) != len(set(common)) or len(common) != calibration['common_periods']
            or not set(common) <= settled):
        raise ValueError('有效共同期数与所选窗口不一致')
    payload = {'schema_version': 1, 'requested_limit': limit, 'maximum_limit': 120,
        'publication_periods': len(periods), 'settled_publication_periods': len(settled),
        'pending_publication_periods': sum(p['status'] == 'pending' for p in periods),
        'first_publication_issue': issues[0] if issues else None,
        'last_publication_issue': issues[-1] if issues else None,
        'common_scored_periods': len(common),
        'first_common_issue': common[0] if common else None,
        'last_common_issue': common[-1] if common else None,
        'prospective_content_sha256': report['content_sha256'],
        'calibration_content_sha256': calibration['content_sha256'],
        'selection': 'latest_original_publications_before_eligibility_filter',
        'note': '窗口按原发布期截取，包含待开奖与未纳入期；有效共同期数另计。'
                '范围只描述当前读取窗口，不代表全部历史，不改变冻结票组。'}
    return {**payload, 'content_sha256': digest(payload)}
