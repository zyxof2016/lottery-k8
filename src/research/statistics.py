"""以开奖期为单位的配对时间块bootstrap及显式比较族校正。"""
import numpy as np
from scipy.stats import t as student_t
from src import native


def adjust_pvalues(pvalues: list[float], method: str = "holm") -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    if not len(p):
        return []
    order = np.argsort(p)
    sorted_p = p[order]
    m = len(p)
    if method == "holm":
        adjusted = np.maximum.accumulate(sorted_p * (m - np.arange(m)))
    elif method == "by":
        # BY允许比较之间任意依赖；仅作探索性FDR指标。
        factors = m * sum(1 / np.arange(1, m + 1)) / np.arange(1, m + 1)
        adjusted = np.minimum.accumulate((sorted_p * factors)[::-1])[::-1]
    else:
        raise ValueError("校正方法须为holm或by")
    result = np.empty(m)
    result[order] = np.minimum(adjusted, 1)
    return result.tolist()


def block_bootstrap_means(values, repeats: int, block_length: int, seed: int):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n, columns = values.shape
    if n < 2 or not np.isfinite(values).all() or block_length < 1:
        raise ValueError("bootstrap需要至少两期有限数据及正块长")
    width = min(block_length, n)
    extended = np.concatenate((values, values[:width]), axis=0)
    prefix = np.vstack((np.zeros((1, columns)), np.cumsum(extended, axis=0)))
    if native.available():
        return native.bootstrap(prefix, n, width, repeats, seed)
    rng = np.random.default_rng(seed % (2 ** 64))
    totals = np.zeros((repeats, columns))
    # 所有策略/指标共用相同的期索引；不拆散同期开奖的80个号码或票组。
    for offset in range(0, n, width):
        size = min(width, n - offset)
        starts = rng.integers(0, n, size=repeats)
        totals += prefix[starts + size] - prefix[starts]
    return totals / n


def inference(values, keys: list[str], config, *, issues=None) -> dict:
    values = np.asarray(values, dtype=float)
    means = values.mean(axis=0)
    adequate = len(values) >= 2 * config.block_length
    rows = {key: {"effect": float(means[i]), "ci95": None,
                  "p_raw": None, "p_holm": None, "q_by": None}
            for i, key in enumerate(keys)}
    from src.play_math import expected_fixed_prize_single
    from src.prizes import fixed_table, current_rules
    from src.math_model import hypergeometric_hit_prob
    if issues is not None and len(issues)!=len(values):
        raise ValueError('奖金尾部核验的期号数须与统计样本一致')
    counts={True:len(values)} if issues is None else {rule:sum(current_rules(i)==rule for i in issues) for rule in (False,True)}
    versions=[('2025350' if rule else '2025349',count) for rule,count in counts.items() if count]
    expected=sum(count/len(values)*expected_fixed_prize_single(config.pick_n,issue) for issue,count in versions)
    material_events=[count*config.tickets*hypergeometric_hit_prob(config.pick_n,h)
                     for issue,count in versions for h,prize in fixed_table(issue)[config.pick_n].items()
                     if count/len(values)*prize*hypergeometric_hit_prob(config.pick_n,h)>=.05*expected]
    expected_tail_events=min(material_events,default=len(values)*config.tickets)
    unsupported = np.asarray([key.endswith(("/fixed_prize", "/fixed_prize_lift")) and
                              expected_tail_events < config.minimum_expected_prize_tail_events for key in keys])
    if adequate:
        boot = block_bootstrap_means(values, config.bootstrap_repeats,
                                     config.block_length, config.seed)
        lower, upper, p = calibrated_block_estimates(values, boot, config.block_length)
        p[np.ptp(values, axis=0) == 0] = 1.0
        p[unsupported] = 1.0
        holm = adjust_pvalues(p.tolist(), "holm")
        by = adjust_pvalues(p.tolist(), "by")
        for i, key in enumerate(keys):
            if unsupported[i]:
                rows[key].update(inference_status="insufficient_material_prize_tail_events_descriptive_only")
                continue
            # Fixed-prize/any-prize tails can have no variation in a short sample.
            # A degenerate bootstrap must not manufacture a significant result.
            if np.ptp(values[:, i]) == 0:
                rows[key].update(ci95=None, p_raw=None, p_holm=None, q_by=None,
                                 inference_status="degenerate_observed_distribution_no_reliable_inference")
                continue
            rows[key].update(ci95=[float(lower[i]), float(upper[i])],
                             p_raw=float(p[i]), p_holm=holm[i], q_by=by[i])
    return {"method": "paired_block_student_t_with_circular_bootstrap_conservative_envelope",
            "unit": "draw_issue", "family": keys, "family_size": len(keys),
            "bootstrap_repeats": config.bootstrap_repeats, "block_length": config.block_length,
            "minimum_resolvable_p": 1 / (config.bootstrap_repeats + 1),
            "expected_material_prize_tail_events": expected_tail_events,
            "prize_tail_rule_periods":dict(versions),
            "minimum_expected_prize_tail_events": config.minimum_expected_prize_tail_events,
            "adequate_block_count": adequate,
            "limitations": ["置信区间为单项区间，非同时置信区间；零样本变异时不输出推断",
                            "时间块近似独立、近似平稳；取块均值t与bootstrap更保守的p值及更宽区间，仍为近似推断",
                            "稀有大奖尾部估计可能不稳定；随机重复不增加真实开奖样本量",
                            "对期望奖金贡献至少5%的奖档，预期事件数不足20时固定奖金仅作描述，禁止显著性声明",
                            "比较族仅覆盖本次配置，不补偿此前探索或未登记试验"],
            "comparisons": rows}


def calibrated_block_estimates(values, boot, block_length):
    """Avoid short-window bootstrap tail overconfidence using finite-block df."""
    values = np.asarray(values, float)
    means = values.mean(axis=0)
    lower, upper = np.quantile(boot, [.025, .975], axis=0)
    centered = boot - means
    p_boot = ((np.abs(centered) >= np.abs(means)).sum(axis=0)+1)/(len(boot)+1)
    groups = np.array_split(np.arange(len(values)), max(2, len(values)//block_length))
    sums = np.asarray([(values[indices]-means).sum(axis=0) for indices in groups])
    se = np.sqrt(len(groups)/(len(groups)-1) * np.square(sums).sum(axis=0))/len(values)
    critical = student_t.ppf(.975, len(groups)-1)
    t_stat = np.divide(np.abs(means), se, out=np.zeros_like(means), where=se>0)
    p_t = 2*student_t.sf(t_stat,len(groups)-1)
    return np.minimum(lower, means-critical*se), np.maximum(upper, means+critical*se), np.maximum(p_boot,p_t)


def effective_dimension(correlation) -> float:
    eigenvalues = np.maximum(np.linalg.eigvalsh(correlation), 0)
    denominator = float(np.square(eigenvalues).sum())
    return float(eigenvalues.sum() ** 2 / denominator) if denominator else 0.0
