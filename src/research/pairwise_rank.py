"""One fixed pairwise candidate, causal replay and jointly corrected comparisons."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.fetcher import load_from_csv, next_issue
from src.pairwise_rank import POLICY
from src.rank_coverage import rankings
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.rank_focus import observations
from src.research.statistics import inference, adjust_pvalues

NAMES = ('pairwise_rank', 'fusion_adaptive', 'ridge_rank', 'uniform')
METRICS = ('top10_hits', 'top20_hits', 'top30_hits', 'top40_hits', 'mean_rank_gain', 'all20_prefix_gain')
REFERENCES = NAMES[1:]


def evaluate(records, config, trace_path=None, baseline=None):
    by_issue = {r.issue: r for r in records}
    series = {name: [] for name in NAMES}; issues = []; candidates = []
    keys = [ref+'/'+metric for ref in REFERENCES for metric in METRICS]
    differences = []; previous_checked = 0
    previous, matrix = baseline if baseline is not None else (None, None)
    old_index = {issue: i for i, issue in enumerate(previous['issues'])} if previous else {}
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    pending = None
    try:
        for issue, cutoff, orders in rankings(records, config, future_issue=next_issue(records), audit=candidates.append):
            candidate = candidates[-1]
            if (cutoff >= issue or candidate['data_cutoff'] != cutoff
                    or candidate['training_cutoff'] and candidate['training_cutoff'] >= issue):
                raise ValueError('Candidate training contains future labels')
            if previous:
                if issue not in old_index: raise ValueError('Original cache missing issue')
                for j, name in enumerate(previous['algorithms']):
                    if orders[name] != matrix[old_index[issue], j].tolist():
                        raise ValueError('Original algorithm changed: '+issue+'/'+name)
                    previous_checked += 1
            if issue not in by_issue:
                pending = candidate
                continue
            observed = {name: observations(orders[name], by_issue[issue].numbers) for name in NAMES}
            for row in observed.values():
                row['all20_prefix_gain'] = 20*81/21-row['minimum_prefix_for_all']
            for name in NAMES: series[name].append(observed[name])
            differences.append([observed['pairwise_rank'][m]-observed[ref][m] for ref in REFERENCES for m in METRICS])
            issues.append(issue)
            if trace:
                trace.write(json.dumps({'issue': issue, 'data_cutoff': cutoff, 'candidate': candidate,
                    'rankings': {n: orders[n] for n in NAMES}, 'draw_numbers': sorted(by_issue[issue].numbers),
                    'observations': observed}, separators=(',', ':'))+'\n')
    finally:
        if trace: trace.close()
    if not issues: raise ValueError('No rolling periods')
    width = min(400, len(issues)); windows = {'full': slice(None), 'recent400': slice(-width, None)}
    stats = {}; joint_keys = []; raw = []
    for window, subset in windows.items():
        stats[window] = inference(np.asarray(differences)[subset], keys, config, issues=issues[subset])
        for key, item in stats[window]['comparisons'].items():
            joint_keys.append(window+'/'+key); raw.append(item['p_raw'] if item['p_raw'] is not None else 1.)
    joint = dict(zip(joint_keys, adjust_pvalues(raw)))
    for window in stats:
        for key, item in stats[window]['comparisons'].items():
            item['p_holm_joint'] = joint[window+'/'+key] if item['p_raw'] is not None else None
    blocks = np.array_split(np.arange(len(issues)), min(4, len(issues)))
    def mean(rows): return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    summaries = {name: {'full': mean(rows), 'recent400': mean(rows[-width:]),
        'blocks': [{'first_issue': issues[int(b[0])], 'last_issue': issues[int(b[-1])],
                    'periods': len(b), **mean([rows[int(i)] for i in b])} for b in blocks]}
        for name, rows in series.items()}
    reasons = []
    if len(issues) < 400: reasons.append('Fewer than 400 evaluation periods')
    for ref in REFERENCES:
        for window in stats:
            item = stats[window]['comparisons'][ref+'/top20_hits']
            if not (item['effect'] >= POLICY['minimum_effect'] and item['ci95'] and item['ci95'][0] > 0
                    and item['p_holm_joint'] is not None and item['p_holm_joint'] < .05):
                reasons.append(window+'/'+ref+': Top20 effect/interval/joint-Holm gate failed')
        if any(a['top20_hits'] <= b['top20_hits'] for a, b in zip(summaries['pairwise_rank']['blocks'], summaries[ref]['blocks'])):
            reasons.append(ref+': direction differs across chronological blocks')
    return {'schema_version': 1, 'mode': 'retrospective_exploratory_not_future_confirmation',
        'policy': dict(POLICY), 'config': config.to_dict(), 'source': source_snapshot(),
        'history_sha256': history_digest(records), 'periods': len(issues), 'first_issue': issues[0], 'last_issue': issues[-1],
        'strategies': summaries, 'inference': stats, 'joint_family': joint_keys, 'joint_family_size': len(joint_keys),
        'original_algorithm_rankings_checked': previous_checked, 'all_original_rankings_unchanged': previous is not None,
        'fallback_predictions': sum(c['fallback'] for c in candidates), 'next_candidate': pending,
        'gate': {'historical_pass': not reasons, 'default_replacement_allowed': False,
                 'future_confirmation_required': True, 'reasons': reasons},
        'limitations': ['One fixed candidate; no seed, window or penalty search.',
            'Current draw is learned only after prediction. 1200 pairs are one draw, not 1200 independent periods.',
            'All 36 full/recent comparisons share a joint Holm family; historical data have been explored before.',
            'Ranking signals are not calibrated probabilities and do not guarantee all winners lead or a jackpot.']}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-meta', type=Path); parser.add_argument('--baseline-matrix', type=Path)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    baseline = None
    if args.baseline_meta:
        meta = json.loads(args.baseline_meta.read_text())
        if meta['history_sha256'] != hashlib.sha256(args.history.read_bytes()).hexdigest():
            raise ValueError('Original cache uses a different history')
        baseline = meta, np.load(args.baseline_matrix)
    from datetime import datetime, timezone
    preflight = {'created_before_run': datetime.now(timezone.utc).isoformat(), 'policy': POLICY,
        'config': ResearchConfig().to_dict(), 'source': source_snapshot(),
        'input_sha256': hashlib.sha256(args.history.read_bytes()).hexdigest(),
        'primary_metric': 'top20_hits', 'comparators': REFERENCES, 'joint_family_size': 36,
        'secondary_metric': 'minimum_prefix_for_all', 'holdout_note': 'recent400 is historical, not a pristine future test'}
    write_new(args.output/'preflight.json', preflight)
    trace = args.output/'trace.jsonl.gz'
    report = evaluate(load_from_csv(args.history), ResearchConfig(), trace, baseline)
    report['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope = write_new(args.output/'report.json', report)
    print(json.dumps({'sha256': envelope['sha256'], 'periods': report['periods'],
        'strategies': {n: v['full'] for n, v in report['strategies'].items()},
        'gate': report['gate'], 'original_algorithm_rankings_checked': report['original_algorithm_rankings_checked']}, ensure_ascii=False))


if __name__ == '__main__': main()
