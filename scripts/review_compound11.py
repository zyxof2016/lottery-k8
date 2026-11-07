"""Reproduce exact cash-recovery comparison and a descriptive same-pool replay."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from src.compound11 import allocation_certificate, profile
from src.fetcher import load_from_csv
from src.optimizer import generate_optimized_portfolio
from src.play_math import settle_tickets
from src.play_plans import NumberMode, generate_compound
from src.prizes import current_rules
from src.research.audit import history_digest, source_snapshot, write_new


def replay(records, seed, mode, trace):
    totals = {name: Counter() for name in ('compound', 'return_allocation')}
    extra_returns = []
    with gzip.open(trace, 'xt', encoding='utf-8') as output:
        for draw in records:
            original = generate_compound(10,draw.issue,11,seed,mode)
            _, candidate, _ = generate_optimized_portfolio(draw.issue,seed,'compound11_return',
                per_issue=mode == NumberMode.PER_ISSUE)
            assert set(original.compound_numbers) == {n for ticket in candidate for n in ticket}
            results = {}
            for name, tickets in [('compound',original.expanded_tickets()),('return_allocation',candidate)]:
                r = settle_tickets(10,draw.numbers,tickets,issue=draw.issue)
                observed = {'fixed_prize':r['prize_fixed'], 'fixed_break_even':r['prize_fixed'] >= 22,
                    'fixed_profitable':r['prize_fixed'] > 22,'any_prize':r['hit_any'],
                    'top_prize':r['hit_top'],'floating_tickets':r['floating_top_hits']}
                totals[name].update(observed);results[name]=observed
            assert not results['compound']['fixed_break_even'] or results['return_allocation']['fixed_break_even']
            if results['return_allocation']['fixed_break_even'] and not results['compound']['fixed_break_even']:
                extra_returns.append(draw.issue)
            output.write(json.dumps({'issue':draw.issue,'pool_numbers':original.compound_numbers,
                'pool_hits':len(set(original.compound_numbers)&draw.numbers),'results':results})+'\n')
    return {'periods':len(records),'first_issue':records[0].issue,'last_issue':records[-1].issue,
        'seed':seed,'number_mode':mode.value,'extra_fixed_return_issues':extra_returns,
        'strategies':{name:{**values,'cost':22*len(records),'fixed_net':values['fixed_prize']-22*len(records),
            'fixed_break_even_rate':values['fixed_break_even']/len(records),
            'fixed_profitable_rate':values['fixed_profitable']/len(records)} for name,values in totals.items()},
        'scope':'posthoc_structure_counterfactual_not_actual_candidate_publications',
        'note':'相同号码池与22元预算，按期号奖表回放；没有搜索种子或用历史冠军选参数。浮动奖不补零结算，固定奖金仅作描述。'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--history',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=886688)
    parser.add_argument('--number-mode',choices=['fixed','per_issue'],default='fixed')
    args=parser.parse_args()
    records=load_from_csv(args.history)
    if not records:
        raise ValueError('需要有效开奖历史')
    args.output.mkdir(parents=True,exist_ok=False)
    original=generate_compound(10,records[-1].issue,11,args.seed,NumberMode(args.number_mode))
    _,candidate,_=generate_optimized_portfolio(records[-1].issue,args.seed,'compound11_return',
        per_issue=args.number_mode=='per_issue')
    trace=args.output/'trace-v1.jsonl.gz'
    report={'kind':'exact_uniform_cash_recovery_optimization_and_descriptive_replay',
        'baseline':profile(original.expanded_tickets(),records[-1].issue),
        'return_allocation':profile(candidate,records[-1].issue),
        'certificate':allocation_certificate(current_rules(records[-1].issue)),
        'replay':replay(records,args.seed,NumberMode(args.number_mode),trace),
        'history_sha256':history_digest(records),'source':source_snapshot(),
        'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest(),
        'prediction_accuracy_improved':False,'production_deployed':False,
        'original_compound_preserved':True,'inference':None}
    receipt=write_new(args.output/'report-v1.json',report)
    print(json.dumps({'sha256':receipt['sha256'],'baseline_return':report['baseline']['fixed_break_even'],
        'optimized_return':report['return_allocation']['fixed_break_even'],
        'replay':report['replay']},ensure_ascii=False))


if __name__=='__main__':
    main()
