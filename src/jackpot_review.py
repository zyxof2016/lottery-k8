"""Read-only ticket diagnostics for the independently frozen jackpot trial."""
from src.fetcher import load_from_csv
from src.prizes import load_official_prizes
from src.recommendations import review_tickets
from src.research.audit import digest


def ticket_review(report, data):
    """Keep the original trial, its source locks and content digest unchanged."""
    draws = {r.issue: r for r in load_from_csv(data / 'kl8_history.csv')} if report['periods'] else {}
    periods = []
    for period in report['periods']:
        issue = period['issue']
        draw = draws.get(issue)
        if (draw is None) != (period['status'] == 'pending'):
            raise ValueError('头奖复盘开奖状态不一致')
        official = load_official_prizes(data, issue, draw)
        rows = []
        for plan in period['rows']:
            detail = review_tickets(plan['tickets'], draw.numbers if draw else None,
                                    issue=issue, official=official)
            if detail['summary'] != plan['summary']:
                raise ValueError('头奖逐注复盘与原汇总不一致')
            tickets = []
            for ticket in detail['tickets']:
                numbers = set(ticket['numbers'])
                tickets.append({**ticket,
                    'nonwinning_numbers': None if draw is None else sorted(numbers - draw.numbers),
                    'distance_to_top': None if draw is None else 10 - ticket['hits']})
            maximum = detail['summary']['max_ticket_hits']
            if [t['hits'] for t in tickets] != plan['ticket_hits'] and draw is not None:
                raise ValueError('头奖逐注命中与原记录不一致')
            rows.append({'key': plan['key'], 'tickets': tickets,
                'best_ticket_indices': [] if draw is None else [t['index'] for t in tickets if t['hits'] == maximum],
                'prize_basis': detail['prize_basis'],
                'official_prizes_sha256': detail['official_prizes_sha256'],
                'explanation_limit': detail['explanation_limit']})
        periods.append({'issue': issue, 'source_sha256': period['source_sha256'],
                        'draw_numbers': None if draw is None else draw.sorted_numbers(), 'rows': rows})
    payload = {'schema_version': 1, 'trial_content_sha256': report.get('content_sha256'), 'periods': periods}
    return {**payload, 'content_sha256': digest(payload)}
