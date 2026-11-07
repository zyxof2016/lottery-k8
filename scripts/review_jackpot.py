"""Re-evaluate sealed OOS rankings for pick-ten jackpots; never select near-hit winners."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from src.fetcher import load_from_csv
from src.jackpot import NAME, certificate, generate, observation, comparison
from src.optimizer import generate_optimized_portfolio
from src.play_math import expand_compound
from src.probability import portfolio_top
from src.research.audit import digest, history_digest, read_checked, write_new
from src.research.pool11_accuracy import CANDIDATES, LABELS

SOURCES = ('src/jackpot.py', 'scripts/review_jackpot.py', 'src/probability.py',
           'src/optimizer.py', 'src/play_math.py', 'src/compound11.py')
POLICY = {'version': 1, 'budget': 22, 'bets': 11, 'pick_n': 10,
          'primary_metric': 'any_ticket_hits_10', 'secondary_metrics': ['at_least9', 'at_least8', 'max_hits'],
          'seed_search': False, 'model_or_parameter_search': False,
          'scope': 'retrospective_exploratory_from_sealed_oos_trace_not_actual_issued_jackpot_tickets',
          'default_model_replacement_allowed': False}


def evaluate(rows, seed=886688, trace_path=None):
    totals = {}; issues = []; previous = None
    handle = gzip.open(trace_path, 'wt', encoding='utf-8') if trace_path else None
    try:
        for row in rows:
            issue = row['issue']; draw = set(row['draw_numbers'])
            if (row['data_cutoff'] >= issue or previous is not None and previous >= issue
                    or len(draw) != 20 or any(type(n) is not int or not 1 <= n <= 80 for n in draw)):
                raise ValueError('头奖回放的期号、开奖或输入截止无效')
            plans = {
                'original_fixed_full': (LABELS['original_fixed']+' · 完整复式', expand_compound(10, sorted({n for t in row['tickets']['original_fixed'] for n in t}))),
                'original_per_issue_full': (LABELS['original_per_issue']+' · 完整复式', expand_compound(10, sorted({n for t in row['tickets']['original_per_issue'] for n in t}))),
                'original_return': ('原11号回本组票', row['tickets']['original_fixed']),
                'legacy_spread': ('已有11注分散单式', generate_optimized_portfolio(issue, seed, 'disjoint_11', per_issue=True)[1]),
                NAME: ('均衡11种单式', generate(issue, seed)),
            }
            for key in CANDIDATES:
                ranking = row['rankings'][key]
                if len(ranking) != 80 or set(ranking) != set(range(1,81)):
                    raise ValueError('原冻结80号排名不完整')
                plans['model:'+key] = (LABELS[key]+' · 完整复式', expand_compound(10, ranking[:11]))
            observations = {}
            for key,(label,tickets) in plans.items():
                if len(tickets) != 11 or any(len(t) != 10 or len(set(t)) != 10 for t in tickets):
                    raise ValueError('所有头奖对照必须同为11注选十、22元')
                result = observation(tickets, draw); observations[key] = result
                total = totals.setdefault(key, {'label': label, 'periods': 0, 'head_periods': 0,
                    'top_bets': 0, 'at_least9_periods': 0, 'at_least8_periods': 0,
                    'max_hits_histogram': Counter(), 'uniform_expected_head_periods': 0., 'blocks': {}})
                total['periods'] += 1; total['head_periods'] += result['has_top']; total['top_bets'] += result['top_bets']
                total['at_least9_periods'] += result['at_least9']; total['at_least8_periods'] += result['at_least8']
                total['max_hits_histogram'][result['max_hits']] += 1
                if key == NAME:probability = certificate(tickets)['top_probability']
                elif key == 'legacy_spread':probability = portfolio_top(tickets)['value']
                else:
                    # These relabelled structures have fixed probabilities across issues.
                    probability = total.setdefault('uniform_probability', portfolio_top(tickets)['value']) if total['periods']==1 else total['uniform_probability']
                total['uniform_expected_head_periods'] += probability
            if handle:handle.write(json.dumps({'issue':issue,'data_cutoff':row['data_cutoff'],
                'draw_numbers':sorted(draw),'observations':observations,
                'tickets':{k:v[1] for k,v in plans.items()}},separators=(',',':'))+'\n')
            issues.append(issue); previous = issue
    finally:
        if handle:handle.close()
    if not issues:raise ValueError('头奖回放没有有效期数')
    for total in totals.values():
        total.pop('blocks');total['total_cost']=22*total['periods']
        total['observed_head_rate']=total['head_periods']/total['periods']
        total['max_hits_histogram']={str(k):v for k,v in sorted(total['max_hits_histogram'].items())}
    return {'schema_version':1,'policy':POLICY,'periods':len(issues),'first_issue':issues[0],'last_issue':issues[-1],
        'strategies':totals,'comparison':comparison(issues[-1],seed),'inference':None,
        'head_prediction_advantage_established':False,'default_model_replacement_allowed':False,
        'note':'所有历史票组是此次研究派生，不冒充这些期当时的实际头奖推荐。'
               '主指标仅为选十中十；中8、中9及号码池覆盖不是头奖的替代证据。'
               '各方案在约两千期内理论头奖期数仅约0.002，零头奖无法验证或否定微小概率差异。'
               '不按近失、最高命中或回放冠军挑种子和模型；结构概率与预测优势分别判断。'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    source=read_checked(args.source/'report-v1.json');p=source['payload'];trace=args.source/'trace-v1.jsonl.gz'
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==p['trace_sha256']
    records=load_from_csv(args.source/'input-history.csv');assert history_digest(records)==p['history_sha256']
    write_new(args.output/'protocol-before-run.json',POLICY)
    with gzip.open(trace,'rt') as handle:rows=[json.loads(line) for line in handle]
    assert len(rows)==p['periods']
    for row,record in zip(rows,records[-len(rows):],strict=True):
        assert row['issue']==record.issue and row['draw_numbers']==record.sorted_numbers()
    result=evaluate(rows,p['config']['seed'],args.output/'trace-v1.jsonl.gz')
    root=Path(__file__).resolve().parents[1]
    result.update(source_study_sha256=source['sha256'],source_trace_sha256=p['trace_sha256'],
                  input_history_sha256=p['history_sha256'],trace_sha256=hashlib.sha256((args.output/'trace-v1.jsonl.gz').read_bytes()).hexdigest(),
                  source={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in SOURCES})
    envelope=write_new(args.output/'report-v1.json',result)
    print(json.dumps({'sha256':envelope['sha256'],'periods':result['periods'],
        'head_periods':{k:v['head_periods'] for k,v in result['strategies'].items()},
        'near9':{k:v['at_least9_periods'] for k,v in result['strategies'].items()}},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
