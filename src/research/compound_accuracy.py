"""Causal, complete-compound comparisons; never select a past winner for production."""
import argparse
from dataclasses import replace
import gzip
import json
from math import comb
from pathlib import Path
import shutil

from src.compound_profile import outcome, profile, summarize_outcomes
from src.fetcher import load_from_csv
from src.play_plans import NumberMode, generate_compound
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.statistics import adjust_pvalues, inference

GAMES = ((9, 10), (10, 11))
BASELINES = ('fixed', 'per_issue')
CANDIDATES = ('hot', 'cold', 'fusion_original', 'fusion_focused')
PROTOCOL = {'version': 1, 'games': [list(g) for g in GAMES],
            'baselines': list(BASELINES), 'candidates': list(CANDIDATES),
            'primary_metric': 'any_prize', 'minimum_effect': .02,
            'final_segment_periods': 400, 'seed_search': False, 'parameter_search': False,
            'scope': 'exploratory_causal_replay_not_untouched_confirmation',
            'default_replacement_allowed': False, 'future_confirmation_required': True,
            'note': '完整展开选9复10和选10复11；不改注数、预算或倍投。含零命中返奖的见奖率为主指标，另列命中获奖、返奖、回本及净额。'}


def forecasts(records, config):
    streams = [rolling_forecasts(records, config)]
    streams += [rolling_forecasts(records, replace(config, pick_n=n, top_k=m,
                tickets=comb(m, n), rescue_slots=0)) for n, m in GAMES]
    for original, *focused in zip(*streams, strict=True):
        issue = original['issue']
        cutoffs = [original['data_cutoff'], *(f['data_cutoff'] for f in focused)]
        if any(f['issue'] != issue for f in focused) or len(set(cutoffs)) != 1 or cutoffs[0] >= issue:
            raise ValueError('复式研究的期号或历史截止不一致')
        games = {}
        for (n, m), target in zip(GAMES, focused, strict=True):
            pools = {name: generate_compound(n, issue, m, config.seed, NumberMode(name)).compound_numbers
                     for name in BASELINES}
            pools.update(hot=original['variants']['single:hot_number']['fusion_ranking'][:m],
                         cold=original['variants']['single:cold_number']['fusion_ranking'][:m],
                         fusion_original=original['variants']['fusion_adaptive']['fusion_ranking'][:m],
                         fusion_focused=target['variants']['fusion_adaptive']['fusion_ranking'][:m])
            games[f'{n}:{m}'] = {'pools': pools, 'weight_training_cutoff': target['weight_training_cutoff']}
        yield {'issue': issue, 'data_cutoff': cutoffs[0], 'games': games}


def evaluate(records, config=ResearchConfig(), trace_path=None):
    draws = {r.issue: r for r in records}
    series = {f'{n}:{m}': {name: [] for name in (*BASELINES, *CANDIDATES)} for n, m in GAMES}
    issues = []
    trace = gzip.open(trace_path, 'xt', encoding='utf-8') if trace_path else None
    try:
        for forecast in forecasts(records, config):
            issue = forecast['issue']
            draw = draws[issue].numbers
            observed = {}
            for n, m in GAMES:
                key = f'{n}:{m}'
                observed[key] = {}
                for name, pool in forecast['games'][key]['pools'].items():
                    row = outcome(n, m, len(set(pool) & draw), issue)
                    series[key][name].append(row)
                    observed[key][name] = row
            issues.append(issue)
            if trace:
                trace.write(json.dumps({**forecast, 'draw_numbers': sorted(draw), 'observations': observed},
                                       separators=(',', ':'), allow_nan=False)+'\n')
    finally:
        if trace:
            trace.close()
    if len(issues) < 2:
        raise ValueError('至少需要两期可评估开奖')
    split = max(1, len(issues)-PROTOCOL['final_segment_periods'])
    games, comparisons = {}, []
    keys = [f'{name}/any_prize/minus_{ref}' for name in CANDIDATES
            for ref in (*BASELINES, 'uniform_expectation')]
    for n, m in GAMES:
        game = f'{n}:{m}'
        rows = series[game]
        # Prize eligibility is identical under the historical/current tables;
        # awards themselves were settled above using each draw's actual issue.
        theoretical = profile(n, m, issues[-1])
        reference = theoretical['any_prize']['value']
        differences = [[float(rows[name][i]['any_prize'])-
                        (reference if ref == 'uniform_expectation' else float(rows[ref][i]['any_prize']))
                        for name in CANDIDATES for ref in (*BASELINES, 'uniform_expectation')]
                       for i in range(len(issues))]
        stats_config = replace(config, pick_n=n, top_k=m, tickets=comb(m, n), rescue_slots=0)
        stats = inference(differences, keys, stats_config, issues=issues)
        final = inference(differences[split:], keys, stats_config, issues=issues[split:])
        comparisons.extend([*stats['comparisons'].values(), *final['comparisons'].values()])
        games[game] = {'theoretical': theoretical,
            'strategies': {name: {'full': summarize_outcomes(values, issues, theoretical['cost']),
                'final_segment': summarize_outcomes(values[split:], issues[split:], theoretical['cost']),
                'recent120': summarize_outcomes(values[-120:], issues[-120:], theoretical['cost'])}
                for name, values in rows.items()}, 'inference': stats, 'final_inference': final}
    for row, p in zip(comparisons, adjust_pvalues([r['p_raw'] if r['p_raw'] is not None else 1.
                                                for r in comparisons]), strict=True):
        row['p_holm_joint'] = p if row['p_raw'] is not None else None
    for game in games.values():
        gates = {}
        for name in CANDIDATES:
            checks = [stats['comparisons'][f'{name}/any_prize/minus_{ref}']
                      for stats in (game['inference'], game['final_inference'])
                      for ref in (*BASELINES, 'uniform_expectation')]
            gates[name] = all(row['effect'] >= PROTOCOL['minimum_effect'] and row['ci95']
                             and row['ci95'][0] > 0 and row['p_holm_joint'] is not None
                             and row['p_holm_joint'] < .05 for row in checks)
        game['eligible_for_future_confirmation'] = gates
    return {'protocol': PROTOCOL, 'config': config.to_dict(), 'periods': len(issues),
            'first_issue': issues[0], 'last_issue': issues[-1], 'joint_comparisons': len(comparisons),
            'games': games, 'default_replacement_allowed': False,
            'note': '研究回放，不是当时发布或实际购买的成绩；历史已被研究过，任何通过项仍须未来独立确认。'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = load_from_csv(args.history)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.history, args.output/'input-history.csv')
    write_new(args.output/'protocol.json', {'protocol': PROTOCOL, 'config': ResearchConfig().to_dict(),
              'history_sha256': history_digest(records), 'source': source_snapshot()})
    report = evaluate(records, trace_path=args.output/'trace.jsonl.gz')
    write_new(args.output/'report.json', report)
    for game, result in report['games'].items():
        print(game, 'confirmation gates:', result['eligible_for_future_confirmation'])
        for name, summary in result['strategies'].items():
            print(name, json.dumps({window: {k: summary[window][k] for k in
                  ('periods', 'any_prize_rate', 'fixed_break_even_periods', 'net_fixed')}
                  for window in ('full', 'recent120')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
