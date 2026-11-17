"""Project a verified report for display without changing its canonical evidence."""
import hashlib
import json
import re


DETAIL_FIELDS = ('rows', 'replacements', 'source_overlap')


def selected_period_view(report: dict, requested_issue: str | None = None) -> dict:
    """Keep every period header and aggregate, loading details for one period only."""
    if 'delivery' in report:
        raise ValueError('A display view cannot be projected again')
    if requested_issue is not None and not re.fullmatch(r'\d{7}', requested_issue):
        raise ValueError('Invalid issue')
    periods = report['periods']
    issues = [p['issue'] for p in periods]
    if len(set(issues)) != len(issues) or any(not re.fullmatch(r'\d{7}', i) for i in issues):
        raise ValueError('Invalid or duplicate report periods')
    if any(not isinstance(p.get('rows'), list) for p in periods):
        raise ValueError('Complete verified period details are required')
    selected = next((p for p in periods if p['issue'] == requested_issue), None)
    if selected is None:
        selected = next((p for p in periods if p['status'] == 'settled'), periods[0] if periods else None)
    selected_issue = selected['issue'] if selected else None
    view = {**report, 'periods': [
        {**p, **({name: None for name in DETAIL_FIELDS if name in p} if p is not selected else {}),
         'details_loaded': p is selected} for p in periods]}
    # The root hash still identifies the complete verified source report. This separate
    # hash identifies the projected content; automation is a mutable service heartbeat.
    digest = hashlib.sha256(json.dumps(
        {k: v for k, v in view.items() if k != 'automation'}, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    view['delivery'] = {
        'schema_version': 1, 'mode': 'selected_period', 'requested_issue': requested_issue,
        'selected_issue': selected_issue,
        'selection_fallback': 'requested_issue_outside_window' if requested_issue and requested_issue not in issues else None,
        'complete_issues': [selected_issue] if selected else [],
        'omitted_detail_periods': len(periods) - bool(selected),
        'source_content_sha256': report['content_sha256'], 'view_content_sha256': digest,
        'digest_excludes': ['automation', 'delivery'],
        'note': '仅所选期含完整明细；汇总与来源校验保持完整。根哈希标识完整报告，导出须读取完整接口。',
    }
    return view
