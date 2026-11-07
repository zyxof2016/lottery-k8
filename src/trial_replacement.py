"""Read-only, equal-budget exchanges between actual frozen number pools."""
from collections import defaultdict
from itertools import combinations


def replacement_diagnostics(rows, draw_numbers):
    """Compare archived pools, never construct or retrospectively publish a new pool."""
    by_size = defaultdict(dict)
    for row in rows:
        if row['timing_eligible'] and (row['family'] == 'number_model'
                or row['key'] in (f'model:{row["size"]}', f'uniform:{row["size"]}')):
            group = by_size[row['size']]
            if row['key'] in group:
                raise ValueError('同一期同一候选存在重复记录')
            group[row['key']] = row
    draw = None if draw_numbers is None else set(draw_numbers)
    exchanges, overlaps = [], []
    for size, group in by_size.items():
        base = group.get(f'model:{size}')
        if base is None:
            continue
        pools = {}
        for key, row in group.items():
            pool = set(row['summary']['unique_numbers'])
            if (len(pool) != size or row['summary']['coverage_count'] != size
                    or row['summary']['bets'] != base['summary']['bets']
                    or row['summary']['cost'] != base['summary']['cost']):
                raise ValueError('替换对照必须保持相同不同号码数、注数与成本')
            pools[key] = pool
        reference = pools[base['key']]
        for key, row in group.items():
            if key == base['key']:
                continue
            pool = pools[key]; added, removed = pool-reference, reference-pool
            rescued = None if draw is None else sorted(added & draw)
            lost = None if draw is None else sorted(removed & draw)
            exchanges.append({'key': key, 'label': row['label'], 'size': size, 'issue': row['issue'],
                'reference': base['key'], 'cost': row['summary']['cost'], 'bets': row['summary']['bets'],
                'is_uniform_control': key == f'uniform:{size}',
                'eligible': bool(draw is not None and row['eligible'] and base['eligible']),
                'source_sha256': row['source_sha256'], 'reference_sha256': base['source_sha256'],
                'shared_numbers': sorted(pool & reference), 'added_numbers': sorted(added),
                'removed_numbers': sorted(removed), 'exchanged_count': len(added),
                'rescued_winners': rescued, 'lost_winners': lost,
                'candidate_hits': None if draw is None else len(pool & draw),
                'reference_hits': None if draw is None else len(reference & draw),
                'hit_delta': None if draw is None else len(rescued)-len(lost),
                'score_flat': row.get('score_evidence', {}).get('flat')})
        sources = [r for r in group.values() if r['key'] != f'uniform:{size}']
        for a, b in combinations(sources, 2):
            first, second = pools[a['key']], pools[b['key']]
            common = len(first & second)
            overlaps.append({'size': size, 'first': a['key'], 'first_label': a['label'],
                'second': b['key'], 'second_label': b['label'], 'common_count': common,
                'union_count': len(first | second), 'jaccard': common/len(first | second),
                'uniform_expected_common': size*size/80,
                'selection_correlation': (80*common-size*size)/(size*(80-size)),
                'first_score_flat': a.get('score_evidence', {}).get('flat'),
                'second_score_flat': b.get('score_evidence', {}).get('flat')})
    return exchanges, overlaps


def replacement_summaries(periods):
    groups = defaultdict(list)
    for period in periods:
        for row in period['replacements']:
            if row['eligible']:
                groups[row['key']].append(row)
    summaries = []
    for key, rows in groups.items():
        rows = sorted(rows, key=lambda row: row['issue'])
        summaries.append({'key': key, 'label': rows[0]['label'], 'size': rows[0]['size'],
            'is_uniform_control': rows[0]['is_uniform_control'], 'periods': len(rows),
            'issues': [r['issue'] for r in rows],
            'total_exchanged_count': sum(r['exchanged_count'] for r in rows),
            'total_rescued_winners': sum(len(r['rescued_winners']) for r in rows),
            'total_lost_winners': sum(len(r['lost_winners']) for r in rows),
            'total_hit_delta': sum(r['hit_delta'] for r in rows),
            'mean_hit_delta': sum(r['hit_delta'] for r in rows)/len(rows),
            'better_periods': sum(r['hit_delta'] > 0 for r in rows),
            'tied_periods': sum(r['hit_delta'] == 0 for r in rows),
            'worse_periods': sum(r['hit_delta'] < 0 for r in rows),
            'trace': [{'issue': r['issue'], 'rescued': len(r['rescued_winners']),
                'lost': len(r['lost_winners']), 'hit_delta': r['hit_delta'],
                'source_sha256': r['source_sha256'], 'reference_sha256': r['reference_sha256']}
                for r in rows],
            'scope': 'actual_same_size_same_cost_pairs_descriptive_not_selection'})
    return summaries
