"""七个历史启发式专家的80号排序证据；全部输入严格截止于目标期之前。"""
import hashlib

import numpy as np
from scipy.stats import rankdata

from src.fetcher import DrawRecord
from src import native

EXPERTS = ("hot_number", "cold_number", "omission", "follow_last",
           "avoid_last_hot", "odd_even_balance", "zone_rotation")


def seeded_rng(seed: int, *parts) -> np.random.Generator:
    digest = hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def rank_numbers(scores, seed: int, issue: str, tag: str) -> list[int]:
    # 同分由固定种子打破；不使用开奖号作为排序输入。
    ties = seeded_rng(seed, issue, tag).random(80)
    return (np.lexsort((ties, -np.asarray(scores))) + 1).tolist()


def score_experts(history: list[DrawRecord], window: int, *, packed=None) -> np.ndarray:
    if not history:
        raise ValueError("专家评分需要历史数据")
    if native.available():
        return native.scores(native.pack_history(history) if packed is None else packed, window)
    freq = np.zeros(80)
    for record in history[-window:]:
        freq[np.asarray(sorted(record.numbers)) - 1] += 1
    omit = np.full(80, len(history), dtype=float)
    unseen = np.ones(80, dtype=bool)
    for age, record in enumerate(reversed(history)):
        indices = np.asarray(sorted(record.numbers)) - 1
        fresh = indices[unseen[indices]]
        omit[fresh] = age
        unseen[indices] = False
        if not unseen.any():
            break
    last = np.zeros(80)
    last[np.asarray(sorted(history[-1].numbers)) - 1] = 1
    avoid = freq.copy()
    avoid[last == 1] = -1
    prefer_odd = freq[1::2].sum() > freq[::2].sum()
    parity = freq.copy()
    parity[(np.arange(1, 81) % 2 == 1) != prefer_odd] = -1
    zone_counts = freq.reshape(4, 20).sum(axis=1)
    zone = freq.copy()
    zone[np.repeat(zone_counts != zone_counts.min(), 20)] = -1
    raw = (freq, -freq, omit, last, avoid, parity, zone)
    # 统一成[0,1]中秩，避免量纲影响融合；这些数值不声称是概率。
    return np.asarray([(rankdata(row, method="average") - 1) / 79 for row in raw])


def fit_weights(past_hit_lifts: list[list[float]], shrinkage: float,
                active: list[int] | None = None) -> np.ndarray:
    active = list(range(len(EXPERTS))) if active is None else active
    equal = np.zeros(len(EXPERTS))
    equal[active] = 1 / len(active)
    if len(past_hit_lifts) < 2:
        return equal
    values = np.asarray(past_hit_lifts)[:, active]
    covariance = np.atleast_2d(np.cov(values, rowvar=False))
    scale = max(float(np.trace(covariance) / len(active)), 1e-4)
    regularized = 0.5 * covariance + 0.5 * np.eye(len(active)) * scale
    signal = np.linalg.solve(regularized, values.mean(axis=0))
    signal -= signal.max()
    soft = np.exp(np.clip(signal, -20, 0))
    soft /= soft.sum()
    learned = np.zeros(len(EXPERTS))
    learned[active] = soft
    return shrinkage * equal + (1 - shrinkage) * learned
