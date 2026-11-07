"""Portfolio probabilities under uniform 20-of-80 draws, preserving overlap."""
from functools import lru_cache
from math import comb, fsum, sqrt

import numpy as np

from src.play_math import PRIZE_TABLE, expected_fixed_prize_single
from src import native
from src.prizes import rules_metadata


def _contains_probability(size):
    return comb(80 - size, 20 - size) / comb(80, 20) if size <= 20 else 0.0


def portfolio_top(tickets):
    unique = sorted(set(tuple(sorted(t)) for t in tickets))
    if not unique:
        return {"value": 0.0, "method": "exact", "bounds": [0.0, 0.0]}
    if len(unique) <= 18:
        masks = [sum(1 << (n - 1) for n in t) for t in unique]
        terms = []
        def visit(start, union, sign):
            for i in range(start, len(masks)):
                merged = union | masks[i]
                if merged.bit_count() <= 20:
                    terms.append(sign * _contains_probability(merged.bit_count()))
                    visit(i + 1, merged, -sign)
        visit(0, 0, 1)
        value = max(0.0, min(1.0, fsum(terms)))
        return {"value": value, "method": "exact_inclusion_exclusion", "bounds": [value, value]}
    if len({len(t) for t in unique}) == 1 and len(set(n for t in unique for n in t)) == sum(map(len, unique)):
        size, count = len(unique[0]), len(unique)
        value = fsum((-1) ** (j + 1) * comb(count, j) * _contains_probability(j * size)
                     for j in range(1, min(count, 20 // size) + 1))
        return {"value": value, "method": "exact_disjoint_inclusion_exclusion", "bounds": [value, value]}
    lower = max(_contains_probability(len(t)) for t in unique)
    upper = min(1.0, sum(_contains_probability(len(t)) for t in unique))
    # No pretend precision for large overlapping rare-event portfolios.
    return {"value": upper, "method": "union_upper_bound", "bounds": [lower, upper]}


@lru_cache(maxsize=128)
def _cached_portfolio(tickets, primary_n, samples, seed, rule_issue=None):
    rng = np.random.default_rng(seed)
    any_count = 0
    packed = native.pack_tickets(tickets) if native.available() else None
    for start in range(0, samples, 512):
        size = min(512, samples - start)
        indices = np.argpartition(rng.random((size, 80)), 20, axis=1)[:, :20]
        if packed is not None:
            any_count += native.any_count(indices, packed)
            continue
        drawn = np.zeros((size, 81), dtype=bool)
        drawn[np.arange(size)[:, None], indices + 1] = True
        won = np.zeros(size, dtype=bool)
        for n in sorted(set(map(len, tickets))):
            group = [t for t in tickets if len(t) == n]
            prize_hits = list(PRIZE_TABLE[n]) + [n]
            for offset in range(0, len(group), 256):
                hits = drawn[:, np.asarray(group[offset:offset + 256])].sum(axis=2)
                won |= np.isin(hits, prize_hits).any(axis=1)
        any_count += int(won.sum())
    p = any_count / samples
    z = 1.959963984540054
    center = (p + z*z/(2*samples)) / (1 + z*z/samples)
    half = z * sqrt(p*(1-p)/samples + z*z/(4*samples*samples)) / (1+z*z/samples)
    return {"top_prize": portfolio_top([t for t in tickets if len(t) == primary_n]),
            "any_prize": {"value": p, "method": "uniform_draw_monte_carlo_preserving_ticket_overlap",
                          "samples": samples, "seed": seed, "mc_standard_error": sqrt(p * (1-p) / samples),
                          "mc_ci95": [max(0, center-half), min(1, center+half)]},
            "expected_fixed_prize": sum(expected_fixed_prize_single(len(t), rule_issue) for t in tickets),
            "rules": rules_metadata(rule_issue),
            "assumption": "每期从80个号码中均匀无放回抽取20个；不代表模型预测能力"}


def portfolio_probabilities(tickets, primary_n=10, samples=32768, seed=88321, *, issue=None):
    canonical = tuple(sorted(tuple(sorted(t)) for t in tickets))
    if not canonical or any(len(t) not in PRIZE_TABLE or len(t) != len(set(t)) or any(n < 1 or n > 80 for n in t) for t in canonical):
        raise ValueError("无效票组")
    if (primary_n == 10 and len(canonical) == 11 and all(len(t) == 10 for t in canonical)
            and len({n for t in canonical for n in t}) == 11):
        from src.compound11 import probabilities
        return probabilities(canonical, issue)
    from src.prizes import current_rules
    rule_issue = None if current_rules(issue) else '2025349'
    result = _cached_portfolio(canonical, primary_n, samples if len(tickets) <= 80 else 8192, seed, rule_issue)
    return {**result, 'rules':rules_metadata(issue)}
