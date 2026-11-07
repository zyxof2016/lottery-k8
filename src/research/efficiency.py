"""Strict rolling historical replay for fixed versioned portfolio profiles.

Exploratory even though each forecast excludes the current/future outcomes.
This is not a prospective confirmation window and never issues historical bets.
"""
import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.efficiency import BUDGETS, efficiency_plans
from src.fetcher import load_from_csv
from src.play_math import PRIZE_TABLE, expected_fixed_prize_single
from src.research.audit import history_digest, source_snapshot, write_new
from src.research.config import ResearchConfig
from src.research.engine import rolling_forecasts
from src.research.scoring import seeded_rng
from src.research.statistics import inference
from src.prizes import SETTLEMENT_VERSION, fixed_table, floating_plays, rules_metadata


def evaluate(records, config, trace_path=None, *, version=2):
    if version not in (1,2,3):
        raise ValueError('未知效率方案版本')
    names = ['original:fusion_adaptive', 'efficiency:compact'] + [
        f'efficiency:{basis}:{budget}' for budget in BUDGETS for basis in ('model', 'uniform')]
    if version>=2:
        names += [f'efficiency:small_prize:{b}' for b in BUDGETS]
    if version>=3:
        names += ['efficiency:wheel4:model','efficiency:wheel4:uniform']
    metrics=('union_lift','any_prize_lift','fixed_break_even_lift') if version>=2 else ('union_lift','any_prize_lift')
    keys = [f'{name}/{metric}' for name in names for metric in metrics]
    keys += [f'model_minus_uniform:{b}/covered_winners' for b in BUDGETS]
    keys += [f'model_minus_original:{b}/covered_winners' for b in BUDGETS]
    paired = []
    if version>=3:
        paired = [('wheel_model_minus_uniform', 'efficiency:wheel4:model', 'efficiency:wheel4:uniform',
                   ('covered_winners','any_prize','fixed_break_even')),
                  ('wheel_uniform_minus_disjoint', 'efficiency:wheel4:uniform', 'efficiency:small_prize:3',
                   ('covered_winners','any_prize','fixed_break_even','max_ticket_hits'))]
        keys += [f'{key}/{metric}' for key, _, _, fields in paired for metric in fields]
    series = {name: [] for name in names}
    differences, issues, recent = [], [], []
    by_issue = {r.issue:r for r in records}
    trace = gzip.open(trace_path, 'wt', encoding='utf-8') if trace_path else None
    try:
        for forecast in rolling_forecasts(records, config):
            if forecast['data_cutoff'] >= forecast['issue']:
                raise ValueError('存在前视数据')
            plans = {'original:fusion_adaptive': forecast['variants']['fusion_adaptive'],
                     **efficiency_plans(forecast, config.seed,version)}
            draw = by_issue[forecast['issue']].numbers
            lookup = np.zeros(81, dtype=bool); lookup[list(draw)] = True
            rng = seeded_rng(config.seed, forecast['issue'], 'efficiency_v1_matched')
            permutations = np.array([np.r_[0, rng.permutation(80)+1] for _ in range(config.random_repeats)])
            observations, row = {}, []
            for name, plan in plans.items():
                tickets = np.asarray(plan['tickets'], dtype=int)
                union = np.unique(tickets)
                hits = lookup[tickets].sum(axis=1)
                prize_table = fixed_table(forecast['issue'])[tickets.shape[1]]
                prize = np.array([prize_table.get(int(h), 0.) for h in hits])
                any_prize = bool(np.any((prize > 0) | (hits == tickets.shape[1])))
                random_hits = lookup[permutations[:, tickets]].sum(axis=2)
                random_any = ((random_hits == tickets.shape[1]) | np.isin(random_hits, list(prize_table))).any(axis=1)
                prize_lookup=np.array([prize_table.get(h,0.) for h in range(11)])
                random_prize=prize_lookup[random_hits].sum(axis=1)
                cost=len(tickets)*2.
                fixed_break_even=int(prize.sum()>=cost)
                random_break_even=float((random_prize>=cost).mean())
                covered = int(lookup[union].sum())
                baseline = len(union) / 4
                item = {'bets': len(tickets), 'cost': len(tickets)*2., 'coverage': len(union),
                        'repeated_positions': int(tickets.size)-len(union), 'covered_winners': covered,
                        'covered_per_yuan': covered/(len(tickets)*2.), 'max_ticket_hits': int(hits.max()),
                        'any_prize': int(any_prize), 'fixed_prize': float(prize.sum()),
                        'uniform_expected_hits': baseline,
                        'union_lift': covered-baseline, 'matched_any_prize': float(random_any.mean()),
                        'matched_any_prize_mcse': float(random_any.std(ddof=1)/config.random_repeats**.5),
                        'any_prize_lift': int(any_prize)-float(random_any.mean()),
                        'expected_fixed_prize': len(tickets)*expected_fixed_prize_single(tickets.shape[1],forecast['issue']),
                        'fixed_net':float(prize.sum())-cost,'fixed_roi':(float(prize.sum())-cost)/cost,
                        'fixed_break_even':fixed_break_even,'matched_fixed_break_even':random_break_even,
                        'fixed_break_even_lift':fixed_break_even-random_break_even,
                        'floating_top_tickets':int((hits==tickets.shape[1]).sum()) if tickets.shape[1] in floating_plays(forecast['issue']) else 0}
                if version>=3:
                    prize_union = np.unique(tickets[(prize>0) | (hits==tickets.shape[1])])
                    item['covered_winners_without_prize'] = int(lookup[np.setdiff1d(union,prize_union)].sum())
                    item['winning_positions_in_losing_bets'] = int(hits[(prize==0)&(hits!=tickets.shape[1])].sum())
                series[name].append(item); observations[name] = item
                row.extend(item[m] for m in metrics)
            row.extend(observations[f'efficiency:model:{b}']['covered_winners']-
                       observations[f'efficiency:uniform:{b}']['covered_winners'] for b in BUDGETS)
            row.extend(observations[f'efficiency:model:{b}']['covered_winners']-
                       observations['original:fusion_adaptive']['covered_winners'] for b in BUDGETS)
            row.extend(observations[a][metric]-observations[b][metric]
                       for _, a, b, fields in paired for metric in fields)
            differences.append(row); issues.append(forecast['issue'])
            entry = {'issue':forecast['issue'], 'data_cutoff':forecast['data_cutoff'],
                     'weight_training_cutoff':forecast['weight_training_cutoff'],
                     'observations':observations}
            if trace:
                trace.write(json.dumps({**entry, 'tickets':{n:p['tickets'] for n,p in plans.items()}}, ensure_ascii=False)+'\n')
            recent.append(entry); recent = recent[-20:]
    finally:
        if trace: trace.close()
    if not differences:
        raise ValueError('没有可评估的OOS期数')
    summary = {}
    for name, rows in series.items():
        fields = rows[0]
        avg = lambda block: {k:float(np.mean([r[k] for r in block])) for k in fields}
        blocks = np.array_split(np.arange(len(rows)), config.stability_blocks)
        summary[name] = {'mean':avg(rows), 'recent120':avg(rows[-120:]),
                         'stability':[{'first_issue':issues[int(b[0])], 'last_issue':issues[int(b[-1])],
                                       'periods':len(b), **avg([rows[int(i)] for i in b])} for b in blocks if len(b)]}
    theory = {}
    if version>=3:
        from src.concentration import exact_portfolio, pair_wheel
        for label, issue in (('legacy','2025349'), ('current','2025350')):
            theory[label] = {
                'disjoint':exact_portfolio([list(range(i,i+4)) for i in (1,5,9)],issue=issue),
                'wheel':exact_portfolio(pair_wheel(range(1,7)),issue=issue)}
    return {'schema_version':version, 'profile_version':version,'settlement_version':SETTLEMENT_VERSION,
            'structure_theory':theory,
            'prize_basis':'按期号的基础固定奖；不含浮动奖、派奖及限赔调整，收益仅作描述',
            'rule_versions':[rules_metadata('2025349'),rules_metadata('2025350')],
            'audit_scope':'exploratory_strict_rolling_replay_not_live_recommendations',
            'generated_at':datetime.now(timezone.utc).isoformat(), 'history_sha256':history_digest(records),
            'source':source_snapshot(), 'config':config.to_dict(), 'periods':len(issues),
            'first_issue':issues[0], 'last_issue':issues[-1], 'strategies':summary,
            'inference':inference(differences, keys, config,issues=issues), 'recent':recent,
            'selection_rule':'固定版本方案全量报告；不选择历史冠军、不优化种子、权重、预算或停止日期',
            'objective':'区分覆盖、见小奖与整组回本；集中轮转和分散方案同预算对照，不按历史表现选冠军',
            'baselines':{'union_hits':'exact_uniform_hypergeometric_mean_U_over_4',
                         'any_prize':'shared_per_issue_permutations_preserve_every_ticket_and_exposure',
                         'fixed_prize':'exact_hypergeometric_expectation_descriptive_only',
                         'matched_repeats':config.random_repeats},
            'limitations':['历史已被探索，严格逐期排除未来数据不等于预注册确认。',
                           '覆盖更多开奖号不代表中奖更多；基础固定奖金不含按该期规则的浮动奖、额外派奖和限赔调整。',
                           '按基础奖表的固定奖回本不计浮动奖、额外派奖和限赔调整，不声称完整实际净收益。',
                           '减少重复能提高结构覆盖效率，不能证明模型拥有预测优势。',
                           '置信区间是单项区间；Holm校正仅覆盖当前固定比较族，不能补偿此前探索。']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile-version',type=int,choices=(1,2,3),default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    trace = args.output/'trace.jsonl.gz'
    report = evaluate(load_from_csv(args.history), ResearchConfig(), trace,version=args.profile_version)
    report['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    envelope = write_new(args.output/f'report-v{args.profile_version}.json', report)
    print(json.dumps({'periods':report['periods'],'first':report['first_issue'],
                      'last':report['last_issue'],'sha256':envelope['sha256']},ensure_ascii=False))


if __name__ == '__main__':
    main()
