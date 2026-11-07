"""固定候选数、预算与构票算法下的融合、救援和移除专家消融。"""
from collections import Counter
from itertools import combinations

import numpy as np
from src import native

from .config import ResearchConfig
from .scoring import EXPERTS, rank_numbers, seeded_rng


def variant_names() -> list[str]:
    return ([f"single:{name}" for name in EXPERTS]
            + ["fusion_equal", "fusion_adaptive", "rescue_all", "rescue_random", "weight_perturbed"]
            + [f"without:{name}" for name in EXPERTS]
            + [f"rescue:{name}" for name in EXPERTS]
            + ["tradeoff:0", "tradeoff:1"])


def construct_tickets(pool: list[int], evidence, config: ResearchConfig,
                      alpha: float) -> list[list[int]]:
    if native.available():
        return native.tickets(pool, evidence, config.pick_n, config.tickets, alpha)
    exposures = Counter()
    tickets = []
    seen = set()
    for _ in range(config.tickets):
        order = sorted(pool, key=lambda n: (
            -(alpha * evidence[n - 1] + (1 - alpha) / (1 + exposures[n])), pool.index(n)))
        ticket = tuple(sorted(order[:config.pick_n]))
        if ticket in seen:
            # 常规重复仅需少量候选；不展开组合列表。
            ticket = next(tuple(sorted(c)) for c in combinations(order, config.pick_n)
                          if tuple(sorted(c)) not in seen)
        seen.add(ticket)
        tickets.append(list(ticket))
        exposures.update(ticket)
    return tickets


def make_forecast(issue: str, scores: np.ndarray, weights: np.ndarray,
                  config: ResearchConfig, weight_cutoff: str | None,
                  loo_weights: dict | None = None) -> dict:
    if scores.shape != (len(EXPERTS), 80) or not np.isfinite(scores).all():
        raise ValueError("专家评分必须为有限的7×80矩阵")
    rankings = [rank_numbers(row, config.seed, issue, "shared_ties") for row in scores]
    expert_top = {name: rankings[i][:config.top_k] for i, name in enumerate(EXPERTS)}
    variants = {}
    for name in variant_names():
        w = weights.copy()
        alpha = config.evidence_weight
        rescue_experts = []
        rescue_random = False
        if name.startswith("single:"):
            w[:] = 0
            w[EXPERTS.index(name.split(":", 1)[1])] = 1
        elif name == "fusion_equal":
            w[:] = 1 / len(EXPERTS)
        elif name.startswith("without:"):
            expert = name.split(":", 1)[1]
            if loo_weights is not None:
                w = loo_weights[expert].copy()
            else:
                w[EXPERTS.index(expert)] = 0
                w /= w.sum()
        elif name == "weight_perturbed":
            w *= np.where(np.arange(len(EXPERTS)) % 2, 1 + config.perturbation, 1 - config.perturbation)
            w /= w.sum()
        elif name == "rescue_all":
            rescue_experts = seeded_rng(config.seed, issue, "rescue_order").permutation(len(EXPERTS)).tolist()
        elif name.startswith("rescue:"):
            rescue_experts = [EXPERTS.index(name.split(":", 1)[1])]
        elif name == "rescue_random":
            rescue_random = True
        elif name.startswith("tradeoff:"):
            alpha = float(name.split(":")[1])
        fused = w @ scores
        ranked = rank_numbers(fused, config.seed, issue, "shared_ties")
        slots = config.rescue_slots if rescue_experts or rescue_random else 0
        core = ranked[:config.top_k - slots]
        rescue = []
        origins = {}
        if rescue_random and slots:
            remaining = [n for n in range(1, 81) if n not in core]
            rescue = seeded_rng(config.seed, issue, "random_rescue").choice(
                remaining, size=slots, replace=False).tolist()
            origins = {str(n): ["uniform_random"] for n in rescue}
        elif rescue_experts and slots:
            # 循环救援；只从专家自身Top-K提名，且总池大小严格保持K。
            for rank in range(config.top_k):
                for expert in rescue_experts:
                    n = rankings[expert][rank]
                    if n not in core and n not in rescue:
                        rescue.append(n)
                        origins[str(n)] = [EXPERTS[expert]]
                    if len(rescue) == slots:
                        break
                if len(rescue) == slots:
                    break
        pool = core + rescue
        tickets = construct_tickets(pool, fused, config, alpha)
        exposures = Counter(n for ticket in tickets for n in ticket)
        union = sorted(exposures)
        mass = sum(float(fused[n - 1]) for n in pool)
        variants[name] = {
            "weights": w.tolist(), "evidence_weight": alpha,
            "fusion_ranking": ranked, "fusion_top_k": ranked[:config.top_k],
            "core": core, "rescue": rescue, "rescue_sources": origins,
            "removed_from_fusion": sorted(set(ranked[:config.top_k]) - set(pool)),
            "candidate_pool": pool, "tickets": tickets, "final_union": union,
            "exposures": {str(n): exposures[n] for n in union},
            "not_ticketed": [n for n in pool if n not in exposures],
            "evidence_retention": sum(float(fused[n - 1]) for n in union) / mass if mass else 1.0,
            "ticket_mean_evidence": sum(float(fused[n - 1]) for ticket in tickets for n in ticket)
                                    / (config.tickets * config.pick_n),
            "coverage_count": len(union), "cost": config.tickets * 2.0,
        }
    if config.primary_variant not in variants:
        raise ValueError("未知primary_variant")
    return {"issue": issue, "weight_training_cutoff": weight_cutoff,
            "score_kind": "rank_evidence_not_probability", "numbers": list(range(1, 81)),
            "expert_scores": {name: scores[i].tolist() for i, name in enumerate(EXPERTS)},
            "expert_top_k": expert_top, "variants": variants}


def number_evidence(forecast: dict, variant: str, draw_numbers=None) -> list[dict]:
    """完整80号漏斗视图；开奖标签可选，仅在结算后传入。"""
    plan = forecast["variants"][variant]
    rank = {n: i + 1 for i, n in enumerate(plan["fusion_ranking"])}
    rows = []
    for n in range(1, 81):
        in_pool = n in plan["candidate_pool"]
        exposure = plan["exposures"].get(str(n), 0)
        reason = ("ticketed" if exposure else "not_selected_by_ticket_objective" if in_pool
                  else "replaced_by_rescue" if n in plan["removed_from_fusion"] else "below_candidate_cutoff")
        rows.append({"number": n, "expert_scores": {name: scores[n - 1] for name, scores in forecast["expert_scores"].items()},
                     "nominating_experts": [name for name, numbers in forecast["expert_top_k"].items() if n in numbers],
                     "fusion_rank": rank[n], "in_core": n in plan["core"], "rescued": n in plan["rescue"],
                     "in_candidate_pool": in_pool, "ticket_exposure": exposure, "reason": reason,
                     "draw_hit": None if draw_numbers is None else n in draw_numbers})
    return rows
