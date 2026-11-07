"""Reproducible same-input, same-seed Python/Rust comparison; no production writes."""
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def workload():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from src import native
    from src.fetcher import load_from_csv
    from src.research.scoring import score_experts
    from src.research.pipeline import construct_tickets
    from src.research.config import ResearchConfig
    from src.research.statistics import block_bootstrap_means
    from src.play_math import settle_tickets
    from src.probability import _cached_portfolio
    from src.research.engine import evaluate
    records = load_from_csv(ROOT/'data/kl8_history.csv')[-300:]
    rng = np.random.default_rng(88321)
    tickets = [sorted(rng.choice(np.arange(1,81),10,replace=False).tolist()) for _ in range(80)]
    values = rng.normal(size=(1989,163))
    config = ResearchConfig(top_k=30, tickets=10)
    evidence = rng.random(80)
    def timed(fn):
        times=[]
        for _ in range(3):
            start=time.perf_counter(); value=fn(); times.append(time.perf_counter()-start)
        digest=hashlib.sha256(json.dumps(value, sort_keys=True, default=lambda a:a.tolist()).encode()).hexdigest()
        return {'seconds':statistics.median(times),'sha256':digest}
    results = {
        'scoring_100':timed(lambda:[score_experts(records,30).tolist() for _ in range(100)]),
        'tickets_200':timed(lambda:[construct_tickets(list(range(1,31)),evidence,config,.5) for _ in range(200)]),
        'settlement_100x80':timed(lambda:[settle_tickets(10,r.numbers,tickets) for r in records[:100]]),
        'bootstrap_1989x163x999':timed(lambda:block_bootstrap_means(values,999,20,88321)),
    }
    def probability():
        _cached_portfolio.cache_clear()
        return _cached_portfolio(tuple(map(tuple,tickets)),10,32768,88321)
    results['probability_80x32768'] = timed(probability)
    def research():
        report = evaluate(records, ResearchConfig(), limit=120)
        return {key:report[key] for key in ('periods','statistics','weights','primary_comparison')}
    results['rolling_oos_120'] = timed(research)
    results['native']=native.available()
    results['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(json.dumps(results))


if __name__=='__main__':
    if '--child' in sys.argv:
        workload()
    else:
        results={}
        for mode in ('0','1'):
            env={**os.environ,'LOTTERY_NATIVE':mode,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
            results['rust' if mode=='1' else 'python']=json.loads(subprocess.check_output([sys.executable,__file__,'--child'],cwd=ROOT,env=env))
        for key in results['python']:
            if isinstance(results['python'][key],dict):
                a,b=results['python'][key],results['rust'][key]
                if a['sha256']!=b['sha256']:raise SystemExit('Result mismatch: '+key)
                b['speedup']=a['seconds']/b['seconds']
        results['method']='3 sequential repetitions, median wall time, isolated processes, identical seeds and output SHA256; peak RSS is whole workload process'
        target=ROOT/'benchmarks/results/rust-kernels.json';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(results,indent=2))
        print(json.dumps(results,indent=2))
