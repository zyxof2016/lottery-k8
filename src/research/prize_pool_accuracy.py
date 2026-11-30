"""Predeclared game-specific replay, including pick-ten SINGLE ten numbers."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from math import comb
from pathlib import Path
import shutil

import numpy as np

from src.compound_profile import outcome, profile, summarize_outcomes
from src.fetcher import load_from_csv
from src.play_plans import NumberMode, generate_compound, generate_single_multi
from src.prize_pool import GAMES, METHOD, POLICY, rolling_prize_forecasts
from src.research.audit import environment_snapshot, history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.statistics import adjust_pvalues, inference

REFERENCES = ('fixed', 'per_issue', 'uniform_expectation')
METRICS = ('positive_hit_prize', 'any_prize')
PROTOCOL = {
    'version': 1, 'games': [list(g) for g in GAMES], 'candidate': METHOD,
    'primary_metric': 'positive_hit_prize', 'secondary_metric': 'any_prize',
    'references': list(REFERENCES), 'minimum_effect': .02,
    'final_segment_periods': 400, 'joint_family_size': len(GAMES)*len(REFERENCES)*len(METRICS)*2,
    'seed_search': False, 'parameter_search': False,
    'default_replacement_allowed': False, 'future_confirmation_required': True,
    'scope': 'exploratory_causal_replay_not_untouched_confirmation',
    'note': '固定每期10注20元、1注2元、11注22元；不扩大号码池，不把零命中返奖记作正向命中奖。',
}


def legacy_plan(n, size, issue, seed, mode):
    if (n, size) == (10, 10):
        return generate_single_multi(n, issue, 1, seed, mode)
    return generate_compound(n, issue, size, seed, mode)


def evaluate(records, config=ResearchConfig(), trace_path=None, progress=None):
    draws = {r.issue: r for r in records}
    series = {f'{n}:{m}': {name: [] for name in ('fixed', 'per_issue', METHOD)} for n, m in GAMES}
    issues = []
    fallbacks = {key: 0 for key in series}
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    try:
        for forecast in rolling_prize_forecasts(records, config):
            issue = forecast['issue']
            observed = {}
            for (n, m), key in zip(GAMES, series, strict=True):
                game = forecast['games'][key]
                pools = {}
                for name in ('fixed', 'per_issue'):
                    plan = legacy_plan(n, m, issue, config.seed, NumberMode(name))
                    pools[name] = sorted({v for t in plan.expanded_tickets() for v in t})
                pools[METHOD] = pools['per_issue'] if game['fallback'] else game['ranking'][:m]
                fallbacks[key] += int(game['fallback'])
                observed[key] = {}
                for name, pool in pools.items():
                    row = outcome(n, m, len(set(pool) & draws[issue].numbers), issue)
                    series[key][name].append(row)
                    observed[key][name] = {**row, 'numbers': pool}
            issues.append(issue)
            if trace:
                trace.write(json.dumps({**forecast, 'draw_numbers': sorted(draws[issue].numbers),
                    'observations': observed}, separators=(',', ':'), allow_nan=False)+'\n')
            if progress and len(issues) % 200 == 0:
                progress(len(issues))
    finally:
        if trace:
            trace.close()
    if len(issues) < 2:
        raise ValueError('预热后至少需要两期可评估开奖')
    split = max(1, len(issues)-PROTOCOL['final_segment_periods'])
    games, all_comparisons = {}, []
    keys = [f'{metric}/minus_{ref}' for metric in METRICS for ref in REFERENCES]
    for n, m in GAMES:
        key = f'{n}:{m}'
        rows = series[key]
        theoretical = profile(n, m, issues[-1])
        references = {'positive_hit_prize': theoretical['positive_hit_prize'],
                      'any_prize': theoretical['any_prize']['value']}
        differences = [[float(rows[METHOD][i][metric])-(references[metric] if ref == 'uniform_expectation'
                        else float(rows[ref][i][metric])) for metric in METRICS for ref in REFERENCES]
                       for i in range(len(issues))]
        stats_config = replace(config, pick_n=n, top_k=m, tickets=comb(m, n), rescue_slots=0)
        stats = inference(differences, keys, stats_config, issues=issues)
        recent = inference(differences[split:], keys, stats_config, issues=issues[split:])
        all_comparisons.extend([*stats['comparisons'].values(), *recent['comparisons'].values()])
        summaries = {name: {window: summarize_outcomes(values[start:], issues[start:], theoretical['cost'])
                    for window, start in (('full', 0), ('final_segment', split), ('recent120', max(0, len(issues)-120)))}
                    for name, values in rows.items()}
        blocks = np.array_split(np.arange(len(issues)), min(config.stability_blocks, len(issues)))
        stability = [{name: summarize_outcomes([values[int(i)] for i in block],
                         [issues[int(i)] for i in block], theoretical['cost'])
                      for name, values in rows.items()} for block in blocks]
        games[key] = {'strategies': summaries, 'theoretical': theoretical,
            'fallback_periods': fallbacks[key], 'stability': stability,
            'inference': stats, 'final_inference': recent}
    adjusted = adjust_pvalues([c['p_raw'] if c['p_raw'] is not None else 1 for c in all_comparisons])
    for row, p in zip(all_comparisons, adjusted, strict=True):
        row['p_holm_joint'] = p if row['p_raw'] is not None else None
    for key, game in games.items():
        checks = [stats['comparisons'][f'positive_hit_prize/minus_{ref}']
                  for stats in (game['inference'], game['final_inference']) for ref in REFERENCES]
        qualified = all(c['effect'] >= PROTOCOL['minimum_effect'] and c['ci95'] and c['ci95'][0] > 0
                        and c['p_holm_joint'] is not None and c['p_holm_joint'] < .05 for c in checks)
        # An increase in positive prizes must not disguise fewer prizes overall.
        qualified = qualified and all(game['strategies'][METHOD][w]['any_prize_rate']
            >= game['strategies']['per_issue'][w]['any_prize_rate'] for w in ('full', 'final_segment'))
        qualified = qualified and all(block[METHOD]['positive_hit_prize_periods']
            > block['per_issue']['positive_hit_prize_periods'] for block in game['stability'])
        game['gate'] = {'historical_pass': bool(qualified), 'default_replacement_allowed': False,
            'future_confirmation_required': True}
    return {'protocol': PROTOCOL, 'policy': POLICY, 'config': config.to_dict(),
        'history_sha256': history_digest(records), 'history_count': len(records),
        'periods': len(issues), 'first_issue': issues[0], 'last_issue': issues[-1],
        'joint_comparisons': len(all_comparisons), 'games': games,
        'default_replacement_allowed': False,
        'note': '历史研究回放，不是当时发布或购买的成绩；全部历史已被探索，仍须未来独立确认。'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    records = load_from_csv(args.history)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.history, args.output/'input-history.csv')
    write_new(args.output/'preflight.json', {'protocol': PROTOCOL, 'policy': POLICY,
        'config': ResearchConfig().to_dict(), 'history_sha256': history_digest(records),
        'source': source_snapshot(), 'environment': environment_snapshot()})
    report = evaluate(records, trace_path=args.output/'trace.jsonl.gz',
                      progress=lambda count: print(f'evaluated {count} issues', flush=True))
    report['trace_sha256'] = hashlib.sha256((args.output/'trace.jsonl.gz').read_bytes()).hexdigest()
    write_new(args.output/'report.json', report)
    print(json.dumps({'periods': report['periods'], 'gates': {k: v['gate'] for k, v in report['games'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
