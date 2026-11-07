"""严格先预测、后附加开奖标签的滚动研究引擎。"""
import json
import gzip
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
from src import native

from src.fetcher import DrawRecord
from src.play_math import PRIZE_TABLE, settle_tickets, expected_fixed_prize_single
from .config import ResearchConfig
from .pipeline import make_forecast, variant_names
from .scoring import EXPERTS, fit_weights, rank_numbers, score_experts, seeded_rng
from .statistics import effective_dimension, inference
from src.prizes import SETTLEMENT_VERSION, fixed_table

METRICS = ("pool_hit_lift", "union_hit_lift", "any_prize_lift", "fixed_prize_lift")


def validate_history(records: list[DrawRecord]):
    if not records or any(len(r.numbers) != 20 or not all(1 <= n <= 80 for n in r.numbers)
                          for r in records):
        raise ValueError("开奖数据须包含每期20个不重复的1～80号码")
    issues = [r.issue for r in records]
    if any(not s.isdigit() or len(s) != 7 for s in issues):
        raise ValueError("期号须为7位数字")
    if issues != sorted(set(issues)) or any(a.draw_date > b.draw_date for a, b in zip(records, records[1:])):
        raise ValueError("开奖数据须按期号严格递增且日期非递减")


def rolling_forecasts(records: list[DrawRecord], config: ResearchConfig,
                      *, future_issue: str | None = None, emit_from: int | None = None):
    validate_history(records)
    first = config.warmup if emit_from is None else emit_from
    if len(records) < config.warmup:
        raise ValueError("历史数据不足warmup")
    if future_issue is not None and (not future_issue.isdigit() or len(future_issue) != 7
                                     or future_issue <= records[-1].issue):
        raise ValueError("预测期号必须晚于所有已知开奖")
    past_lifts = []
    packed_history = native.pack_history(records) if native.available() else None
    weights = np.full(len(EXPERTS), 1 / len(EXPERTS))
    loo_weights = {expert: fit_weights([], config.weight_shrinkage,
                   [j for j in range(len(EXPERTS)) if j != i]) for i, expert in enumerate(EXPERTS)}
    cutoff = None
    end = len(records) + int(future_issue is not None)
    for i in range(config.feature_window, end):
        issue = records[i].issue if i < len(records) else future_issue
        scores = score_experts(records[:i], config.feature_window,
                               packed=None if packed_history is None else packed_history[:i])
        if i >= config.warmup and (i - config.warmup) % config.refit_interval == 0:
            weights = fit_weights(past_lifts[-config.weight_window:], config.weight_shrinkage)
            loo_weights = {expert: fit_weights(past_lifts[-config.weight_window:], config.weight_shrinkage,
                           [j for j in range(len(EXPERTS)) if j != index])
                           for index, expert in enumerate(EXPERTS)}
            cutoff = records[i - 1].issue if past_lifts else None
        if i >= first:
            forecast = make_forecast(issue, scores, weights, config, cutoff, loo_weights)
            forecast.update(data_cutoff=records[i - 1].issue, history_count=i,
                            weight_refit=((i - config.warmup) % config.refit_interval == 0))
            yield forecast
        # 当前开奖结果只在预测产生并交付之后参与下一期的权重训练。
        if i < len(records):
            draw = records[i].numbers
            variance = config.top_k * 0.25 * 0.75 * (80 - config.top_k) / 79
            past_lifts.append([
                (len(set(rank_numbers(row, config.seed, issue, "shared_ties")[:config.top_k]) & draw)
                 - config.top_k / 4) / max(variance ** 0.5, 1)
                for row in scores])
            if len(past_lifts) > config.weight_window:
                past_lifts.pop(0)


def forecast_next(records: list[DrawRecord], issue: str, config: ResearchConfig) -> dict:
    """Exact next forecast using only the last refit's training window.

    Weight fitting is stateless. Earlier refits cannot affect the current fit;
    scores still see the full historical prefix, including omission ages. Keep
    rolling_forecasts as the independent chronological research reference.
    """
    validate_history(records)
    index = len(records)
    if index < config.warmup:
        raise ValueError("历史数据不足warmup")
    if (not issue.isdigit() or len(issue) != 7 or issue <= records[-1].issue):
        raise ValueError("预测期号必须晚于所有已知开奖")
    refit = config.warmup + (index - config.warmup) // config.refit_interval * config.refit_interval
    start = max(config.feature_window, refit - config.weight_window)
    packed = native.pack_history(records) if native.available() else None
    variance = config.top_k * .25 * .75 * (80 - config.top_k) / 79
    scale = max(variance ** .5, 1)
    lifts = []
    for i in range(start, refit):
        scores = score_experts(records[:i], config.feature_window,
                               packed=None if packed is None else packed[:i])
        lifts.append([(len(set(rank_numbers(row, config.seed, records[i].issue,
                                          "shared_ties")[:config.top_k]) & records[i].numbers)
                       - config.top_k / 4) / scale for row in scores])
    weights = fit_weights(lifts, config.weight_shrinkage)
    loo = {expert: fit_weights(lifts, config.weight_shrinkage,
           [j for j in range(len(EXPERTS)) if j != i]) for i, expert in enumerate(EXPERTS)}
    scores = score_experts(records, config.feature_window, packed=packed)
    cutoff = records[refit - 1].issue if lifts else None
    forecast = make_forecast(issue, scores, weights, config, cutoff, loo)
    forecast.update(data_cutoff=records[-1].issue, history_count=index,
                    weight_refit=(index == refit))
    return forecast


def label_forecast(forecast: dict, record: DrawRecord, config: ResearchConfig) -> dict:
    if forecast["issue"] != record.issue or forecast["data_cutoff"] >= record.issue:
        raise ValueError("预测与开奖期号不匹配或存在前视数据")
    draw = record.numbers
    hit_lookup = np.zeros(81, dtype=bool)
    hit_lookup[list(draw)] = True
    # 每期各消融组共享相同随机置换；完整保留票组的重叠与每号曝光结构。
    rng = seeded_rng(config.seed, record.issue, "matched_random")
    permutations = np.asarray([np.r_[0, rng.permutation(80) + 1]
                               for _ in range(config.random_repeats)])
    labels = {}
    for name, plan in forecast["variants"].items():
        result = settle_tickets(config.pick_n, draw, plan["tickets"], issue=record.issue)
        ticket_array = np.asarray(plan["tickets"])
        random_hits = hit_lookup[permutations[:, ticket_array]].sum(axis=2)
        fixed = np.zeros_like(random_hits, dtype=float)
        for hits, prize in fixed_table(record.issue)[config.pick_n].items():
            fixed[random_hits == hits] = prize
        random_any = ((fixed > 0) | (random_hits == config.pick_n)).any(axis=1)
        random_prize = fixed.sum(axis=1)
        expected_prize = config.tickets * expected_fixed_prize_single(config.pick_n, record.issue)
        pool_hits = len(set(plan["candidate_pool"]) & draw)
        union_hits = len(set(plan["final_union"]) & draw)
        labels[name] = {
            "pool_hits": pool_hits, "union_hits": union_hits,
            "any_prize": int(result["hit_any"]), "fixed_prize": result["prize_fixed"],
            "hit_top": int(result["hit_top"]), "max_hits": result["max_hits"],
            "matched_any_prize": float(random_any.mean()),
            "matched_fixed_prize": expected_prize,
            "matched_fixed_prize_method": "exact_hypergeometric_linearity_of_expectation",
            "matched_any_prize_mcse": float(random_any.std(ddof=1) / config.random_repeats ** .5),
            "pool_hit_lift": pool_hits - config.top_k / 4,
            "union_hit_lift": union_hits - len(plan["final_union"]) / 4,
            "any_prize_lift": int(result["hit_any"]) - float(random_any.mean()),
            "fixed_prize_lift": result["prize_fixed"] - expected_prize,
            "funnel": {stage: {"size": len(set(numbers)),
                                "draw_hits": len(set(numbers) & draw),
                                "draw_recall": len(set(numbers) & draw) / 20}
                       for stage, numbers in (("fusion_top_k", plan["fusion_top_k"]),
                           ("core", plan["core"]), ("rescue", plan["rescue"]),
                           ("candidate_pool", plan["candidate_pool"]), ("final_union", plan["final_union"]))},
        }
    return {"issue": record.issue, "date": record.draw_date.isoformat(),
            "draw_numbers": sorted(draw), "variants": labels,
            "expert_hits": {name: len(set(numbers) & draw)
                            for name, numbers in forecast["expert_top_k"].items()}}


class ReportAccumulator:
    def __init__(self, config: ResearchConfig):
        self.config = config
        self.labels = []
        self.weights = []
        self.evidence = {name: [] for name in variant_names()}
        self.coverage = {name: [] for name in variant_names()}
        self.ticket_evidence = {name: [] for name in variant_names()}
        self.score_gram = np.zeros((len(EXPERTS), len(EXPERTS)))
        self.overlap = np.zeros_like(self.score_gram)
        self.refits = []

    def add(self, forecast: dict, labeled: dict):
        self.labels.append(labeled)
        self.weights.append(forecast["variants"]["fusion_adaptive"]["weights"])
        if forecast["weight_refit"]:
            self.refits.append({"issue": forecast["issue"], "training_cutoff": forecast["weight_training_cutoff"]})
        scores = np.asarray([forecast["expert_scores"][name] for name in EXPERTS])
        centered = scores - scores.mean(axis=1, keepdims=True)
        self.score_gram += centered @ centered.T
        for i, a in enumerate(EXPERTS):
            for j, b in enumerate(EXPERTS):
                self.overlap[i, j] += len(set(forecast["expert_top_k"][a]) & set(forecast["expert_top_k"][b])) / self.config.top_k
        for name, plan in forecast["variants"].items():
            self.evidence[name].append(plan["evidence_retention"])
            self.coverage[name].append(plan["coverage_count"])
            self.ticket_evidence[name].append(plan["ticket_mean_evidence"])

    def finish(self, mode: str = "retrospective_exploratory") -> dict:
        if not self.labels:
            raise ValueError("没有可评估期号")
        n = len(self.labels)
        keys = [f"{name}/{metric}" for name in variant_names() for metric in METRICS]
        values = [[row["variants"][name][metric] for name in variant_names() for metric in METRICS]
                  for row in self.labels]
        # 专家增量与救援增量均以同一期配对差衡量，并进入同一校正族。
        comparisons = [(f"increment:{expert}", "fusion_adaptive", f"without:{expert}") for expert in EXPERTS]
        comparisons += [(f"rescue_vs_random:{expert}", f"rescue:{expert}", "rescue_random") for expert in EXPERTS]
        comparisons += [("rescue_all_vs_random", "rescue_all", "rescue_random"),
                        ("adaptive_vs_equal", "fusion_adaptive", "fusion_equal"),
                        ("perturbed_vs_adaptive", "weight_perturbed", "fusion_adaptive")]
        for title, a, b in comparisons:
            for metric in ("pool_hits", "any_prize", "fixed_prize"):
                keys.append(f"{title}/{metric}")
                for i, row in enumerate(self.labels):
                    values[i].append(row["variants"][a][metric] - row["variants"][b][metric])
        issues=[row['issue'] for row in self.labels]
        stats = inference(values, keys, self.config, issues=issues)
        primary_key = f"{self.config.primary_variant}/pool_hit_lift"
        block_sensitivity = {str(width): inference(values, keys, replace(self.config, block_length=width),issues=issues)["comparisons"][primary_key]
                             for width in self.config.sensitivity_block_lengths}
        summaries = {}
        for name in variant_names():
            rows = [row["variants"][name] for row in self.labels]
            summaries[name] = {
                "periods": n, "mean_pool_hits": float(np.mean([r["pool_hits"] for r in rows])),
                "pool_precision": float(np.mean([r["pool_hits"] for r in rows])) / self.config.top_k,
                "pool_draw_recall": float(np.mean([r["pool_hits"] for r in rows])) / 20,
                "any_prize_rate": float(np.mean([r["any_prize"] for r in rows])),
                "total_fixed_prize": sum(r["fixed_prize"] for r in rows),
                "total_cost": n * self.config.tickets * 2,
                "top_periods": sum(r["hit_top"] for r in rows),
                "mean_evidence_retention": float(np.mean(self.evidence[name])),
                "mean_unique_coverage": float(np.mean(self.coverage[name])),
                "mean_ticket_evidence": float(np.mean(self.ticket_evidence[name])),
                "stability": [{"first_issue": self.labels[int(indices[0])]["issue"],
                               "last_issue": self.labels[int(indices[-1])]["issue"],
                               "periods": len(indices),
                               "pool_hit_lift": float(np.mean([rows[int(i)]["pool_hit_lift"] for i in indices])),
                               "any_prize_lift": float(np.mean([rows[int(i)]["any_prize_lift"] for i in indices]))}
                              for indices in np.array_split(np.arange(n), min(n, self.config.stability_blocks))],
            }
        diagonal = np.sqrt(np.maximum(np.diag(self.score_gram), 1e-20))
        correlation = self.score_gram / np.outer(diagonal, diagonal)
        np.fill_diagonal(correlation, 1)
        weights = np.asarray(self.weights)
        hit_matrix = np.asarray([[row["expert_hits"][expert] for expert in EXPERTS] for row in self.labels])
        with np.errstate(invalid="ignore", divide="ignore"):
            hit_correlation = np.corrcoef(hit_matrix, rowvar=False) if n > 1 else np.full((7, 7), np.nan)
        return {"schema_version": 1, "settlement_version":SETTLEMENT_VERSION,
                "prize_basis":"按期号的基础固定奖，不含浮动奖、派奖和限赔调整", "mode": mode, "config": self.config.to_dict(),
                "periods": n, "first_issue": self.labels[0]["issue"], "last_issue": self.labels[-1]["issue"],
                "primary_comparison": f"{self.config.primary_variant}/pool_hit_lift",
                "uniform_baseline": {"pool_expected_hits": self.config.top_k / 4,
                                     "distribution": "Hypergeometric(N=80, successes=20, draws=K)"},
                "matched_random": {"repeats_per_issue": self.config.random_repeats,
                                   "fixed_prize_method": "exact_hypergeometric_expectation",
                                   "any_prize_method": "monte_carlo_with_mcse",
                                   "method": "shared_uniform_number_label_permutations",
                                   "preserves": ["budget", "ticket_sizes", "overlap", "number_exposures"]},
                "strategies": summaries, "statistics": stats, "block_sensitivity": block_sensitivity,
                "effect_units": {"pool_hit_lift": "numbers_per_issue", "union_hit_lift": "numbers_per_issue",
                                 "any_prize_lift": "probability_difference", "fixed_prize_lift": "yuan_per_issue"},
                "experts": {"names": list(EXPERTS), "score_correlation": correlation.tolist(),
                            "hit_correlation": [[float(x) if np.isfinite(x) else None for x in row]
                                                for row in hit_correlation],
                            "mean_top_k_overlap": (self.overlap / n).tolist(),
                            "effective_score_dimension": effective_dimension(correlation),
                            "interpretation": "相关矩阵有效维数是冗余描述，不是独立预测信息源数量"},
                "weights": {"mean": weights.mean(axis=0).tolist(), "std": weights.std(axis=0).tolist(),
                            "mean_l1_change": float(np.abs(np.diff(weights, axis=0)).sum(axis=1).mean()) if n > 1 else 0.0,
                            "refits": self.refits},
                "limitations": ["评分是排序证据，未经概率校准", "选十浮动头奖金额不计入固定奖金",
                                "探索性历史回放不能替代开奖前发布的确认实验"]}


def evaluate(records: list[DrawRecord], config: ResearchConfig, *, output_dir: Path | None = None,
             limit: int | None = None, progress=None) -> dict:
    if limit is not None and limit < 1:
        raise ValueError("limit须为正整数")
    accumulator = ReportAccumulator(config)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
    handle = (output_dir / "trace.jsonl").open("x", encoding="utf-8") if output_dir else None
    index_db = sqlite3.connect(output_dir / "trace-index.sqlite3") if output_dir else None
    if index_db:
        index_db.execute("CREATE TABLE trace (issue TEXT PRIMARY KEY, payload BLOB NOT NULL)")
    try:
        for forecast in rolling_forecasts(records, config):
            index = forecast["history_count"]
            labeled = label_forecast(forecast, records[index], config)
            accumulator.add(forecast, labeled)
            if handle:
                row = json.dumps({"forecast": forecast, "outcome": labeled}, ensure_ascii=False, separators=(",", ":"))
                handle.write(row + "\n")
                index_db.execute("INSERT INTO trace VALUES (?,?)", (forecast["issue"], gzip.compress(row.encode())))
                if len(accumulator.labels) % 10 == 0:
                    index_db.commit()
            if progress:
                progress(len(accumulator.labels), min(limit or len(records), len(records) - config.warmup))
            if limit is not None and len(accumulator.labels) >= limit:
                break
        report = accumulator.finish()
        from .audit import source_snapshot, environment_snapshot, history_digest
        report["reproducibility"] = {"source": source_snapshot(), "environment": environment_snapshot(),
                                     "input_history_sha256": history_digest(records), "input_history_count": len(records),
                                     "input_last_issue": records[-1].issue}
        if output_dir:
            index_db.commit()
            import shutil
            handle.close()
            with (output_dir / "trace.jsonl").open("rb") as raw, gzip.open(output_dir / "trace.jsonl.gz", "wb") as compressed:
                shutil.copyfileobj(raw, compressed)
            (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        if handle:
            handle.close()
        if index_db:
            index_db.close()
