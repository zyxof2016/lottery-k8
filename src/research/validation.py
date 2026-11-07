"""Registered sensitivity runs, null calibration and prospective power planning."""
from dataclasses import replace
from datetime import date, timedelta
from math import ceil, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm

from src.fetcher import DrawRecord
from .config import ResearchConfig
from .engine import evaluate
from .statistics import block_bootstrap_means, adjust_pvalues, calibrated_block_estimates


def power_plan(top_k=30, effect=0.2, power=0.8, alpha=0.05, comparisons=163, design_effect=1.0):
    if not 1 <= top_k <= 80 or effect <= 0 or not 0 < power < 1 or not 0 < alpha < 1 or comparisons < 1 or design_effect < 1:
        raise ValueError("无效的效应大小、检验功效或设计效应")
    variance = top_k * .25 * .75 * (80-top_k) / 79
    z = norm.ppf(1-alpha/(2*comparisons)) + norm.ppf(power)
    return {"minimum_meaningful_effect_numbers_per_issue": effect, "target_power": power,
            "alpha": alpha, "comparisons": comparisons, "design_effect": design_effect,
            "recommended_periods": max(2, ceil(variance * design_effect * z*z / (effect*effect))),
            "assumptions": "正态均值近似、均匀开奖超几何方差、Bonferroni保守规划；不保证实际功效"}


def sensitivity(records, config, limit=120, output_dir=None, progress=None):
    grid = [("base", config)]
    for field, choices in [("feature_window", (15, 60)), ("weight_window", (60, 240)),
                           ("weight_shrinkage", (.5, .9)), ("perturbation", (.05, .2))]:
        grid.extend((f"{field}={value}", replace(config, **{field: value})) for value in choices if value != getattr(config, field))
    rows, pvalues, locations = {}, [], []
    for i, (name, setting) in enumerate(grid):
        if progress:
            progress(i, len(grid))
        report = evaluate(records, setting, limit=limit)
        rows[name] = {"config": setting.to_dict(), "periods": report["periods"],
                      "first_issue": report["first_issue"], "last_issue": report["last_issue"],
                      "comparisons": report["statistics"]["comparisons"], "weights": report["weights"]}
        for key, result in rows[name]["comparisons"].items():
            pvalues.append(result["p_raw"] if result["p_raw"] is not None else 1.)
            locations.append((name, key))
    for (name, key), p in zip(locations, adjust_pvalues(pvalues)):
        rows[name]["comparisons"][key]["p_holm_across_sensitivity_runs"] = p if rows[name]["comparisons"][key]["p_raw"] is not None else None
    return {"mode": "registered_exploratory_one_factor_sensitivity", "grid_frozen_before_execution": [name for name, _ in grid],
            "multiple_comparison_family_size": len(pvalues), "runs": rows, "reproducibility": report["reproducibility"],
            "limitations": ["同一历史上敏感性分析仍属探索；不用于事后挑选确认参数"]}


def _wilson(count, total):
    p = count/total
    center = (p+1.96**2/(2*total))/(1+1.96**2/total)
    half = 1.96*sqrt(p*(1-p)/total+1.96**2/(4*total**2))/(1+1.96**2/total)
    return [max(0, center-half), min(1, center+half)]


def calibrate(config: ResearchConfig, simulations=200, periods=120, full_pipeline_runs=5, progress=None):
    if not 20 <= simulations <= 2000 or not 40 <= periods <= 500 or not 0 <= full_pipeline_runs <= 50:
        raise ValueError("校准参数超出范围")
    rng = np.random.default_rng(config.seed)
    diagnostics = []
    # Exercises this exact bootstrap estimator under iid hypergeometric and
    # serially correlated Gaussian nulls. A separate uniform-draw replay below
    # exercises scoring, adaptive training, rescue and ticket construction.
    for scenario in ("iid_hypergeometric", "ar1_gaussian_rho_0.5"):
        covered = rejected = family_rejected = 0
        for i in range(simulations):
            if progress and i % 5 == 0:
                progress(i + simulations * len(diagnostics), simulations*2+full_pipeline_runs)
            values = rng.hypergeometric(20, 60, config.top_k, (periods, 28)).astype(float) - config.top_k/4
            if scenario.startswith("ar1"):
                values = rng.normal(size=(periods+200, 28))
                for j in range(1, len(values)):
                    values[j] = .5*values[j-1] + sqrt(.75)*values[j]
                values = values[200:]
            boot = block_bootstrap_means(values, config.bootstrap_repeats, config.block_length, config.seed+i)
            means = values.mean(axis=0)
            lower, upper, ps = calibrated_block_estimates(values, boot, config.block_length)
            covered += int(lower[0] <= 0 <= upper[0])
            rejected += int(ps[0] < .05)
            family_rejected += int(min(adjust_pvalues(ps.tolist())) < .05)
        diagnostics.append({"scenario": scenario, "simulations": simulations,
                            "ci95_coverage": covered/simulations, "coverage_binomial_ci95": _wilson(covered, simulations),
                            "primary_false_positive_rate": rejected/simulations, "fpr_binomial_ci95": _wilson(rejected, simulations),
                            "holm_family_false_positive_rate": family_rejected/simulations, "family_size": 28})
    pipeline = []
    for i in range(full_pipeline_runs):
        if progress:
            progress(simulations*2+i, simulations*2+full_pipeline_runs)
        draws = [DrawRecord(f"2025{j+1:03d}", date(2025,1,1)+timedelta(days=j),
                            frozenset(rng.choice(np.arange(1,81), 20, replace=False).tolist()))
                 for j in range(config.warmup+periods)]
        report = evaluate(draws, config, limit=periods)
        stat = report["statistics"]["comparisons"][report["primary_comparison"]]
        pipeline.append({"effect": stat["effect"], "ci95": stat["ci95"], "p_holm": stat["p_holm"],
                         "any_holm_rejection": any(x["p_holm"] is not None and x["p_holm"] < .05 for x in report["statistics"]["comparisons"].values())})
    return {"mode": "null_calibration", "config": config.to_dict(), "periods": periods, "scenarios": diagnostics,
            "full_uniform_draw_pipeline": pipeline,
            "limitations": ["有限次模拟给出的覆盖率与误报率有二项抽样误差", "模拟校准不能证明真实开奖机制或中奖优势"]}
