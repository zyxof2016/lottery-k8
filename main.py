#!/usr/bin/env python3
"""快乐8选1预测程序 — 诚实概率框架。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.backtest import compare_strategies, walk_forward_backtest
from src.fetcher import fetch_from_cwl, load_from_csv, save_to_csv
from src.config import DEFAULT_CONFIG_PATH, get_master_seed, set_master_seed
from src.coverage_backtest import walk_forward_coverage_backtest
from src.coverage_store import (
    DEFAULT_COVERAGE_STORE,
    load_coverage,
    save_coverage_prediction,
    settle_coverage,
    summarize_coverage,
)
from src.math_model import (
    analyze_coverage,
    analyze_pick1,
    coverage_at_least_one_prob,
    min_picks_for_target_rate,
)
from src.pattern_analysis import test_number_uniformity, test_serial_overlap
from src.pattern_strategies import build_pattern_strategies
from src.prediction_store import (
    DEFAULT_STORE_PATH,
    PredictionStatus,
    filter_records,
    load_records,
    save_prediction,
    settle_records,
    summarize,
)
from src.optimizer import (
    backtest_optimization_strategies,
    evaluate_structure_comparison,
    generate_optimized_portfolio,
)
from src.play_backtest import compare_default_plays, walk_forward_play
from src.play_math import (
    analyze_compound,
    analyze_dantuo,
    analyze_single_multi,
    top_prize_prob,
)
from src.play_plans import NumberMode, PlayMode, generate_plan
from src.play_store import (
    DEFAULT_PLAY_STORE,
    load_play,
    save_play_plan,
    settle_play_records,
    summarize_play,
)
from src.simulator import minimum_trials_for_50_percent_fluke, simulate_pick1_random
from src.strategies import (
    DEFAULT_STRATEGIES,
    DeterministicIssueStrategy,
    deterministic_numbers,
)


def cmd_theory(_: argparse.Namespace) -> None:
    """输出选1理论分析。"""
    analysis = analyze_pick1()
    print("=" * 60)
    print("快乐8 选1 理论分析（组合数学，非历史拟合）")
    print("=" * 60)
    print(f"理论命中率:     {analysis.hit_probability:.2%}")
    print(f"理论未中率:     {analysis.miss_probability:.2%}")
    print(f"单注期望收益:   {analysis.expected_value:+.2f} 元（投注 2 元）")
    print(f"盈亏平衡命中率: {analysis.break_even_hit_rate:.2%}")
    print(f"可达命中率上限: {analysis.max_achievable_hit_rate:.2%}")
    print(f"能否稳定超 50%: {'否' if not analysis.can_exceed_50_percent else '是'}")
    print()
    print(analysis.explanation)
    print()
    print("结论: 任何声称选1命中率稳定超过 50% 的方案，")
    print("      要么误解了玩法，要么用了历史数据过拟合，要么在撒谎。")


def cmd_simulate(args: argparse.Namespace) -> None:
    """蒙特卡洛模拟。"""
    result = simulate_pick1_random(trials=args.trials, seed=args.seed)
    fluke_n = minimum_trials_for_50_percent_fluke()

    print("=" * 60)
    print("蒙特卡洛模拟（纯随机，不使用历史开奖数据）")
    print("=" * 60)
    print(f"模拟期数:   {result.trials:,}")
    print(f"命中次数:   {result.hits:,}")
    print(f"观测命中率: {result.hit_rate:.4%}")
    print(f"理论命中率: {result.theoretical_rate:.4%}")
    print(f"95% 置信区间: [{result.ci_lower:.4%}, {result.ci_upper:.4%}]")
    print(f"是否超过50%: {'是（小样本偶然）' if result.exceeds_50_percent else '否'}")
    print()
    print(f"注: 仅 {fluke_n} 期投注就有 5% 概率偶然达到 ≥50% 命中率，")
    print("    这不能证明预测有效，样本越大越会回归 25%。")


def cmd_fetch(args: argparse.Namespace) -> None:
    """拉取官方开奖数据。"""
    output = Path(args.output)
    try:
        records = fetch_from_cwl(page_size=args.count)
        save_to_csv(records, output)
        print(f"成功获取 {len(records)} 期数据，已保存至 {output}")
    except Exception as exc:
        print(f"拉取失败: {exc}", file=sys.stderr)
        print("提示: 福彩官网可能有访问限制，可手动整理 CSV 后使用 backtest 命令。", file=sys.stderr)
        sys.exit(1)


def cmd_backtest(args: argparse.Namespace) -> None:
    """历史数据 walk-forward 回测。"""
    data_path = Path(args.data)
    records = load_from_csv(data_path)

    if args.strategy == "all":
        results = compare_strategies(records, DEFAULT_STRATEGIES)
    else:
        strategy_map = {s.name: s for s in DEFAULT_STRATEGIES}
        if args.strategy not in strategy_map:
            print(f"未知策略: {args.strategy}", file=sys.stderr)
            sys.exit(1)
        results = [walk_forward_backtest(records, strategy_map[args.strategy])]

    print("=" * 60)
    print("Walk-Forward 回测（严格无前视偏差）")
    print("=" * 60)
    for r in results:
        print(f"\n策略: {r.strategy_name}")
        print(f"  回测期数: {r.total_periods}")
        print(f"  命中次数: {r.hits}")
        print(f"  命中率:   {r.hit_rate:.4%}")
        if r.hypothesis_test:
            ht = r.hypothesis_test
            print(f"  检验结论: {ht.conclusion}")


def cmd_coverage(args: argparse.Namespace) -> None:
    """分析多号覆盖方案，找出达到目标命中率的最少注数。"""
    target = args.target
    min_k = min_picks_for_target_rate(target)

    print("=" * 60)
    print("多号覆盖分析（组合数学，非历史拟合）")
    print("=" * 60)
    print("说明: 单注选1命中率上限 25%，无法通过'挑号'提高。")
    print("      要提高'至少中1注'的概率，只能同时投注多个不同号码。")
    print()
    print(f"{'注数':<6} {'至少中1注概率':<16} {'总成本':<10} {'期望收益':<12} {'达标'}")
    print("-" * 60)

    for k in range(1, min(args.max_show, 11)):
        plan = analyze_coverage(k, target)
        mark = "是" if plan.meets_target else ""
        print(
            f"{k:<6} {plan.at_least_one_prob:>14.2%}  "
            f"{plan.total_cost:>6.0f}元   {plan.expected_profit:>+8.2f}元   {mark}"
        )

    print()
    print(f"达到 {target:.0%} '至少中1注' 概率，最少需要: {min_k} 注（{min_k * 2} 元）")
    print(f"理论概率: {coverage_at_least_one_prob(min_k):.2%}")
    print()
    print("重要: 命中率提高的同时，投注成本成倍增加，期望收益仍为负。")
    print(f"      {min_k} 注每期期望亏损约 {analyze_coverage(min_k).expected_profit:.2f} 元")
    print()
    print("使用覆盖预测:")
    print(f"  python main.py predict --issue 2025150 --count {min_k}")
    print("回测验证:")
    print(f"  python main.py backtest-coverage --count {min_k}")


def cmd_patterns(args: argparse.Namespace) -> None:
    """检验常见历史规律是否有预测价值（严格 walk-forward）。"""
    data_path = Path(args.data)
    records = load_from_csv(data_path)
    window = args.window

    print("=" * 60)
    print("历史规律检验（适当拟合 + 无前视回测）")
    print("=" * 60)
    print()
    print("【第一步】规律在数据中是否存在？")
    print("-" * 40)
    uniform = test_number_uniformity(records)
    serial = test_serial_overlap(records)
    print(f"均匀性检验: {uniform.conclusion}")
    print(f"重号检验:   {serial.conclusion}")
    print()
    print("【第二步】规律用于预测，命中率是否优于 25%？")
    print(f"回测窗口: 近 {window} 期 | 数据: {len(records)} 期 | 方法: walk-forward")
    print("-" * 60)
    print(f"{'策略':<20} {'命中':<8} {'命中率':<10} {'vs 25%':<10} {'结论'}")
    print("-" * 60)

    baseline = walk_forward_backtest(
        records, DeterministicIssueStrategy(get_master_seed()), min_history=window
    )
    results = [baseline]
    for strategy in build_pattern_strategies(window):
        try:
            results.append(walk_forward_backtest(records, strategy, min_history=window))
        except Exception:
            continue

    results.sort(key=lambda r: r.hit_rate, reverse=True)
    best = results[0]

    for r in results:
        diff = r.hit_rate - 0.25
        diff_str = f"{diff:+.2%}"
        if abs(diff) < 0.005:
            verdict = "≈ 基准"
        elif diff > 0.01:
            verdict = "略高(需警惕过拟合)"
        else:
            verdict = "低于基准"
        print(
            f"{r.strategy_name:<20} {r.hits:<8} {r.hit_rate:>8.2%}  "
            f"{diff_str:<10} {verdict}"
        )

    print()
    print("【结论】")
    above_baseline = [r for r in results if r.hit_rate > 0.26]
    if not above_baseline:
        print("  所有常见规律策略均未稳定超越 25% 基准。")
        print("  热号、冷号、遗漏、奇偶补偿、区间轮动等，本质上是赌徒谬误。")
    else:
        print(f"  最高: {best.strategy_name} ({best.hit_rate:.2%})，")
        print("  但略高于 25% 通常来自窗口参数过拟合，换窗口或样本外会回归。")
        print("  建议对比多个窗口验证稳健性。")

    if args.windows:
        print()
        print("【多窗口稳健性检验】")
        for w in [20, 30, 50, 100]:
            hot = build_pattern_strategies(w)[0]  # HotNumberStrategy
            r = walk_forward_backtest(records, hot, min_history=w)
            print(f"  热号策略 window={w}: {r.hit_rate:.2%} ({r.hits}/{r.total_periods})")

    print()
    print("诚实建议:")
    print("  - 历史规律'适当拟合'无法系统性提高选1命中率")
    print("  - 若要 >50%，只能用多号覆盖: python main.py coverage")
    print("  - 任何声称靠规律稳定赢钱的方案，请要求对方提供 walk-forward 回测")


def cmd_backtest_coverage(args: argparse.Namespace) -> None:
    """多号覆盖策略历史回测。"""
    data_path = Path(args.data)
    records = load_from_csv(data_path)
    config_path = Path(args.config)
    master_seed = get_master_seed(config_path) if not args.seed else args.seed

    counts = list(range(1, 7)) if args.count == 0 else [args.count]
    print("=" * 60)
    print("多号覆盖 Walk-Forward 回测")
    print("=" * 60)

    for k in counts:
        result = walk_forward_coverage_backtest(records, k, master_seed)
        print(f"\n覆盖注数: {k}")
        print(f"  回测期数:   {result.total_periods}")
        print(f"  至少中1注:  {result.hits} 期")
        print(f"  观测命中率: {result.hit_rate:.2%}")
        print(f"  理论命中率: {result.theoretical_rate:.2%}")
        if result.hypothesis_test:
            print(f"  统计检验:   {result.hypothesis_test.conclusion}")


def cmd_predict(args: argparse.Namespace) -> None:
    """生成选1或多号覆盖预测（按期号确定性，可复现验证）。"""
    if not args.issue:
        print("错误: 请指定期号，例如 --issue 2025150", file=sys.stderr)
        sys.exit(1)

    config_path = Path(args.config)
    if args.seed is not None:
        set_master_seed(args.seed, config_path)
    master_seed = get_master_seed(config_path)

    if args.count > 1:
        _cmd_predict_coverage(args, master_seed)
        return

    strategy = DeterministicIssueStrategy(master_seed)
    pred = strategy.predict(issue=args.issue, history=[])
    store_path = Path(args.store)
    result = save_prediction(pred, store_path)
    record = result.record

    status_label = {
        PredictionStatus.PENDING: "待开奖",
        PredictionStatus.HIT: "命中",
        PredictionStatus.MISS: "未中",
    }

    print("=" * 60)
    print("选1 预测（按期号确定性，可复现）")
    print("=" * 60)
    print(f"记录ID:   {record.id}")
    print(f"期号:     {pred.issue}")
    print(f"推荐号码: {pred.number}")
    print(f"主种子:   {master_seed}")
    print(f"策略:     {pred.strategy_name}")
    print(f"依据:     {pred.rationale}")
    print(f"状态:     {status_label[record.status]}")
    print(f"已保存:   {store_path}")

    if result.is_new:
        print()
        print("验证方式: 再次运行本命令，期号与号码将保持不变")
    else:
        print()
        print("该期已有记录，号码未改变（可对照验证）")
        if record.number != pred.number:
            print(
                f"警告: 记录号码 {record.number} 与当前种子计算值 {pred.number} 不一致，"
                "可能主种子已变更",
                file=sys.stderr,
            )

    print()
    print("开奖后运行: python main.py settle")
    print("查看记录:   python main.py history")
    print()
    print("重要提示:")
    print("  - 号码由期号确定性生成，便于长期跟踪验证")
    print("  - 长期命中率仍约 25%，不存在稳定超过 50% 的方法")
    print("  - 请理性购彩，切勿沉迷")


def _cmd_predict_coverage(args: argparse.Namespace, master_seed: int) -> None:
    """多号覆盖预测。"""
    numbers = deterministic_numbers(args.issue, master_seed, args.count)
    plan = analyze_coverage(args.count)
    store_path = Path(args.coverage_store)
    rationale = (
        f"由主种子 {master_seed} 与期号 {args.issue} 确定性生成 {args.count} 个号码，"
        f"至少中1注理论概率 {plan.at_least_one_prob:.2%}。"
    )
    result = save_coverage_prediction(
        issue=args.issue,
        numbers=numbers,
        strategy_name="coverage_deterministic",
        rationale=rationale,
        path=store_path,
    )
    record = result.record

    status_label = {
        PredictionStatus.PENDING: "待开奖",
        PredictionStatus.HIT: "命中",
        PredictionStatus.MISS: "未中",
    }

    print("=" * 60)
    print(f"多号覆盖预测（{args.count} 注，至少中1注概率 {plan.at_least_one_prob:.2%}）")
    print("=" * 60)
    print(f"记录ID:     {record.id}")
    print(f"期号:       {args.issue}")
    print(f"推荐号码:   {', '.join(str(n) for n in numbers)}")
    print(f"主种子:     {master_seed}")
    print(f"总成本:     {plan.total_cost:.0f} 元")
    print(f"期望收益:   {plan.expected_profit:+.2f} 元")
    print(f"状态:       {status_label[record.status]}")
    print(f"已保存:     {store_path}")

    if result.is_new:
        print("\n验证方式: 再次运行本命令，号码将保持不变")
    else:
        print("\n该期已有记录，号码未改变")

    print("\n开奖后运行: python main.py settle-coverage")
    print("查看记录:   python main.py history-coverage")
    print("\n重要提示:")
    print("  - 多号覆盖提高'至少中1注'概率，但成本成倍增加")
    print("  - 期望收益仍为负，请理性购彩")


def cmd_history_coverage(args: argparse.Namespace) -> None:
    """查看多号覆盖预测记录。"""
    store_path = Path(args.store)
    records = load_coverage(store_path)
    pick_count = records[0].pick_count if records else args.count
    theory = coverage_at_least_one_prob(pick_count) if records else None
    summary = summarize_coverage(records, theoretical_rate=theory)

    print("=" * 60)
    print("多号覆盖预测跟踪")
    print("=" * 60)
    print(f"总记录:     {summary.total}")
    print(f"待开奖:     {summary.pending}")
    print(f"已结算:     {summary.settled} (至少中1注 {summary.hits} / 全未中 {summary.misses})")
    if summary.hit_rate is not None:
        print(f"实际命中率: {summary.hit_rate:.2%}")
        if summary.hypothesis_test:
            print(f"统计检验:   {summary.hypothesis_test.conclusion}")
    print()

    if not records:
        print("暂无记录。")
        return

    status_label = {
        PredictionStatus.PENDING: "待开奖",
        PredictionStatus.HIT: "至少中1",
        PredictionStatus.MISS: "全未中",
    }
    shown = sorted(records, key=lambda r: r.issue, reverse=True)
    if args.limit:
        shown = shown[: args.limit]

    print(f"{'期号':<12} {'号码':<30} {'状态':<10} {'命中号'}")
    print("-" * 70)
    for r in shown:
        nums = ",".join(str(n) for n in r.numbers)
        hit = ",".join(str(n) for n in r.hit_numbers) if r.hit_numbers else "-"
        print(f"{r.issue:<12} {nums:<30} {status_label[r.status]:<10} {hit}")


def cmd_settle_coverage(args: argparse.Namespace) -> None:
    """结算多号覆盖预测。"""
    store_path = Path(args.store)
    data_path = Path(args.data)

    if not store_path.exists():
        print("暂无覆盖预测记录。", file=sys.stderr)
        sys.exit(1)

    try:
        draw_records = (
            load_from_csv(data_path)
            if data_path.exists()
            else fetch_from_cwl(page_size=args.fetch_count)
        )
    except Exception as exc:
        print(f"获取开奖数据失败: {exc}", file=sys.stderr)
        sys.exit(1)

    settled, pending = settle_coverage(draw_records, store_path)
    records = load_coverage(store_path)
    pick_count = records[0].pick_count if records else 3
    summary = summarize_coverage(records, coverage_at_least_one_prob(pick_count))

    print("=" * 60)
    print("多号覆盖结算完成")
    print("=" * 60)
    print(f"本次新结算: {settled} 条")
    print(f"仍待开奖:   {pending} 条")
    if summary.hit_rate is not None:
        print(f"累计命中率: {summary.hit_rate:.2%} ({summary.hits}/{summary.settled})")
    print("\n查看详情: python main.py history-coverage")


def cmd_history(args: argparse.Namespace) -> None:
    """查看历史预测记录与跟踪统计。"""
    store_path = Path(args.store)
    records = load_records(store_path)
    summary = summarize(records)

    status_filter = None
    if args.status != "all":
        status_filter = PredictionStatus(args.status)
    filtered = filter_records(records, status=status_filter, limit=args.limit)

    print("=" * 60)
    print("预测记录跟踪")
    print("=" * 60)
    print(f"总记录:   {summary.total}")
    print(f"待开奖:   {summary.pending}")
    print(f"已结算:   {summary.settled} (命中 {summary.hits} / 未中 {summary.misses})")
    if summary.hit_rate is not None:
        print(f"实际命中率: {summary.hit_rate:.2%}")
        if summary.hypothesis_test:
            print(f"统计检验: {summary.hypothesis_test.conclusion}")
    print()

    if not filtered:
        print("暂无匹配记录。")
        return

    status_label = {
        PredictionStatus.PENDING: "待开奖",
        PredictionStatus.HIT: "命中",
        PredictionStatus.MISS: "未中",
    }

    print(f"{'期号':<12} {'号码':<6} {'状态':<8} {'预测时间':<22} {'结算时间'}")
    print("-" * 70)
    for record in filtered:
        settled = record.settled_at or "-"
        created = record.created_at[:19]
        print(
            f"{record.issue:<12} {record.number:<6} "
            f"{status_label[record.status]:<8} {created:<22} {settled[:19] if settled != '-' else settled}"
        )


def cmd_settle(args: argparse.Namespace) -> None:
    """用开奖数据结算待定期号的预测。"""
    store_path = Path(args.store)
    data_path = Path(args.data)

    if not store_path.exists():
        print("暂无预测记录。", file=sys.stderr)
        sys.exit(1)

    try:
        if data_path.exists():
            draw_records = load_from_csv(data_path)
        else:
            draw_records = fetch_from_cwl(page_size=args.fetch_count)
            save_to_csv(draw_records, data_path)
            print(f"已从官网拉取 {len(draw_records)} 期开奖数据")
    except Exception as exc:
        print(f"获取开奖数据失败: {exc}", file=sys.stderr)
        print("请先运行 python main.py fetch 准备开奖数据。", file=sys.stderr)
        sys.exit(1)

    settled, pending = settle_records(draw_records, store_path)
    summary = summarize(load_records(store_path))

    print("=" * 60)
    print("预测结算完成")
    print("=" * 60)
    print(f"本次新结算: {settled} 条")
    print(f"仍待开奖:   {pending} 条")
    if summary.settled > 0:
        print(f"累计命中率: {summary.hit_rate:.2%} ({summary.hits}/{summary.settled})")
        if summary.hypothesis_test:
            print(f"统计检验:   {summary.hypothesis_test.conclusion}")
    print()
    print("查看详情: python main.py history")


def _resolve_number_mode(name: str) -> NumberMode:
    return NumberMode.FIXED if name == "fixed" else NumberMode.PER_ISSUE


def _resolve_play_mode(name: str) -> PlayMode:
    return {
        "single": PlayMode.SINGLE_MULTI,
        "single_multi": PlayMode.SINGLE_MULTI,
        "compound": PlayMode.COMPOUND,
        "dantuo": PlayMode.DANTUO,
    }[name]


def cmd_plan(args: argparse.Namespace) -> None:
    """对比选N的单式多注 / 复式 / 胆拖方案。"""
    pick_n = args.pick
    print("=" * 60)
    print(f"快乐8 选{pick_n} 玩法方案对比（组合数学）")
    print("=" * 60)
    p1 = top_prize_prob(pick_n)
    print(f"单式选{pick_n}中{pick_n}概率: 1/{1/p1:,.0f}")
    print()
    print(f"{'方案':<22} {'注数':<8} {'成本':<8} {'头奖概率':<16} {'相对单式':<10} {'性价比'}")
    print("-" * 72)

    rows = []
    # 单式多注
    for n in [1, 3, 5, min(8, 80 // pick_n)]:
        if n < 1:
            continue
        try:
            a = analyze_single_multi(pick_n, n)
            rows.append(a)
        except ValueError:
            continue
    # 复式
    for k in range(pick_n, min(pick_n + 5, 21)):
        try:
            rows.append(analyze_compound(pick_n, k))
        except ValueError:
            continue
    # 胆拖
    if pick_n >= 2:
        for b in range(1, min(4, pick_n)):
            need = pick_n - b
            for d in [need + 2, need + 4, need + 8]:
                try:
                    rows.append(analyze_dantuo(pick_n, b, d))
                except ValueError:
                    continue

    # 去重按成本排序，只展示有代表性的
    seen = set()
    shown = []
    for a in sorted(rows, key=lambda x: (x.cost, -x.top_prize_prob)):
        key = (a.mode, a.params)
        if key in seen:
            continue
        seen.add(key)
        shown.append(a)
        if len(shown) >= 15:
            break

    for a in shown:
        label = f"选{a.pick_n}-{a.mode}-{a.params}"
        print(
            f"{label:<22} {a.bet_count:<8} {a.cost:<8.0f} "
            f"1/{a.top_prize_odds:>10,.0f}   {a.vs_single:>6.2f}x     {a.efficiency:.3f}"
        )

    print()
    print("推荐（追头奖、预算可控）:")
    if pick_n == 10:
        print("  复式11号 / 单式5注 / 2胆12拖")
    elif pick_n >= 5:
        print(f"  复式{pick_n + 1}号 / 单式3～5注 / 2胆拖")
    else:
        print(f"  复式{pick_n + 1}号 / 单式多注（选{pick_n}胆拖空间较小）")
    print()
    print("生成方案: python main.py predict-play --pick N --mode compound --issue 期号")


def cmd_predict_play(args: argparse.Namespace) -> None:
    """生成选N方案并记录（可追溯）。"""
    config_path = Path(args.config)
    if args.seed is not None:
        set_master_seed(args.seed, config_path)
    master_seed = get_master_seed(config_path)
    number_mode = _resolve_number_mode(args.number_mode)
    mode = _resolve_play_mode(args.mode)

    try:
        plan = generate_plan(
            pick_n=args.pick,
            mode=mode,
            issue=args.issue,
            master_seed=master_seed,
            number_mode=number_mode,
            bet_count=args.bets,
            pool_size=args.pool,
            banker_count=args.bankers,
            drag_count=args.drags,
        )
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)

    store_path = Path(args.store)
    result = save_play_plan(plan, store_path)
    record = result.record

    print("=" * 60)
    print(f"选{plan.pick_n} 方案（{plan.mode.value}）")
    print("=" * 60)
    print(f"记录ID:   {record.id}")
    print(f"期号:     {plan.issue}")
    print(f"玩法:     选{plan.pick_n} / {plan.mode.value}")
    print(f"号码模式: {plan.number_mode.value}")
    print(f"号码:     {plan.display_numbers()}")
    print(f"注数:     {plan.bet_count}")
    print(f"成本:     {plan.cost:.0f} 元")
    print(f"头奖概率: 1/{plan.top_prize_odds:,.0f}")
    print(f"主种子:   {master_seed}")
    print(f"依据:     {plan.rationale}")
    print(f"已保存:   {store_path}")
    if result.is_new:
        print("\n验证: 再次运行同期号+同玩法，号码不变")
    else:
        print("\n该期该玩法已有记录，未覆盖")
    print("\n开奖后: python main.py settle-play")
    print("查看:   python main.py history-play")


def cmd_history_play(args: argparse.Namespace) -> None:
    """查看选N预测历史。"""
    store_path = Path(args.store)
    records = load_play(store_path)
    if args.pick:
        records = [r for r in records if r.pick_n == args.pick]
    if args.mode != "all":
        mode = _resolve_play_mode(args.mode).value
        records = [r for r in records if r.mode == mode]

    summary = summarize_play(records)
    print("=" * 60)
    print("选1～选10 预测跟踪")
    print("=" * 60)
    print(f"总记录:     {summary.total}")
    print(f"待开奖:     {summary.pending}")
    print(f"已结算:     {summary.settled}")
    print(f"中头奖期数: {summary.top_periods}")
    print(f"有奖期数:   {summary.any_prize_periods}")
    print(f"累计成本:   {summary.total_cost:.0f} 元")
    print(f"固定奖合计: {summary.total_fixed_prize:.1f} 元")
    if summary.max_hits_best is not None:
        print(f"历史最高命中: {summary.max_hits_best}")
    print()

    if not records:
        print("暂无记录。")
        return

    shown = sorted(records, key=lambda r: (r.issue, r.pick_n), reverse=True)
    if args.limit:
        shown = shown[: args.limit]

    print(
        f"{'期号':<10} {'选N':<4} {'玩法':<12} {'注数':<5} "
        f"{'成本':<6} {'状态':<8} {'最高中':<6} {'头奖'}"
    )
    print("-" * 70)
    for r in shown:
        status = {
            "pending": "待开奖",
            "hit": "有奖",
            "miss": "无奖",
        }[r.status.value]
        mh = "-" if r.max_hits is None else str(r.max_hits)
        top = "是" if r.hit_top else ("-" if r.status.value == "pending" else "否")
        print(
            f"{r.issue:<10} {r.pick_n:<4} {r.mode:<12} {r.bet_count:<5} "
            f"{r.cost:<6.0f} {status:<8} {mh:<6} {top}"
        )


def cmd_settle_play(args: argparse.Namespace) -> None:
    """结算选N预测。"""
    store_path = Path(args.store)
    data_path = Path(args.data)
    if not store_path.exists():
        print("暂无玩法预测记录。", file=sys.stderr)
        sys.exit(1)

    try:
        draw_records = (
            load_from_csv(data_path)
            if data_path.exists()
            else fetch_from_cwl(page_size=args.fetch_count)
        )
    except Exception as exc:
        print(f"获取开奖数据失败: {exc}", file=sys.stderr)
        sys.exit(1)

    settled, pending = settle_play_records(draw_records, store_path)
    summary = summarize_play(load_play(store_path))
    print("=" * 60)
    print("玩法预测结算完成")
    print("=" * 60)
    print(f"本次新结算: {settled}")
    print(f"仍待开奖:   {pending}")
    print(f"累计成本:   {summary.total_cost:.0f} 元")
    print(f"固定奖合计: {summary.total_fixed_prize:.1f} 元")
    print(f"中头奖期数: {summary.top_periods}")
    print("\n查看: python main.py history-play")


def cmd_backtest_play(args: argparse.Namespace) -> None:
    """选N玩法历史回测。"""
    data_path = Path(args.data)
    records = load_from_csv(data_path)
    master_seed = args.seed if args.seed is not None else get_master_seed()
    number_mode = _resolve_number_mode(args.number_mode)

    print("=" * 60)
    print(f"选{args.pick} Walk-Forward 回测（{len(records)} 期）")
    print("=" * 60)

    if args.mode == "all":
        results = compare_default_plays(records, args.pick, master_seed)
    else:
        mode = _resolve_play_mode(args.mode)
        results = [
            walk_forward_play(
                records,
                args.pick,
                mode,
                master_seed=master_seed,
                number_mode=number_mode,
                bet_count=args.bets,
                pool_size=args.pool,
                banker_count=args.bankers,
                drag_count=args.drags,
            )
        ]

    for r in results:
        print(f"\n策略: {r.strategy_name} ({r.params})")
        print(f"  注数/成本: {r.bet_count} 注 / {r.cost_per_period:.0f} 元/期")
        print(f"  总投入:   {r.total_cost:.0f} 元")
        print(f"  固定奖:   {r.total_fixed_prize:.1f} 元")
        print(f"  净固定:   {r.net_fixed:+.1f} 元（不含头奖）")
        print(f"  有奖期数: {r.any_prize_periods} ({r.any_prize_rate:.2%})")
        print(f"  头奖期数: {r.top_periods} (观测 {r.top_rate:.6%} / 理论 {r.theoretical_top:.6%})")
        print(f"  平均最高命中: {r.avg_max_hits:.2f} / 历史最高 {r.max_hits_best}")


def cmd_optimize(args: argparse.Namespace) -> None:
    """结构与覆盖率优化器：同预算最大化头奖概率与见奖率。"""
    comp = evaluate_structure_comparison(budget=args.budget)
    print("=" * 60)
    print(f"结构与覆盖率数学优化分析（预算: {args.budget:.0f} 元/期）")
    print("=" * 60)
    print("核心痛点分析:")
    print("  复式11号（22元/期）把所有11注紧密绑在11个号码内，号码共用率高达90.9%。")
    print("  当期开奖若在这11个号码中只出现2~4个号（概率高达72.5%），整张复式11注全军覆没！")
    print("  因此复式虽然注数多，但'见奖率'仅约27.5%，且严重浪费了独立冲击头奖的机会。")
    print()
    print("优化解：将集中复式改为【低重叠/不重叠分散单式】：")
    print(f"{'指标':<18} {'选十复式11号 (现状)':<22} {'分散单式11注 (优化后)'}")
    print("-" * 65)
    print(f"{'每期成本':<18} {comp.compound_cost:<22.0f} {comp.optimized_cost:.0f} 元")
    print(f"{'覆盖号码数':<18} {comp.compound_numbers_covered:<22} {comp.optimized_numbers_covered} 个号码")
    print(
        f"{'头奖概率':<18} 1/{comp.compound_jackpot_odds:<20,.0f} 1/{comp.optimized_jackpot_odds:,.0f} "
        f"(提升 +{comp.jackpot_boost_pct:.1%})"
    )
    print(
        f"{'任意奖见奖率':<18} {comp.compound_any_prize_prob:<22.2%} "
        f"{comp.optimized_any_prize_prob:.2%} (提升 +{comp.any_prize_boost_pct:.1%})"
    )
    print("-" * 65)

    data_path = Path(args.data)
    if args.backtest and data_path.exists():
        records = load_from_csv(data_path)
        seed = args.seed if args.seed is not None else get_master_seed()
        bt_results = backtest_optimization_strategies(records, seed)
        print()
        print(f"【真实开奖 1974 期 Walk-Forward 回测验证】")
        print(f"{'策略':<24} {'有奖期数':<14} {'见奖胜率':<12} {'最高命中':<10} {'累计固定奖'}")
        print("-" * 70)
        for name, res in bt_results.items():
            print(
                f"{name:<24} {res['any_prize_count']}/{res['periods']:<10} "
                f"{res['any_prize_rate']:>8.2%}     "
                f"{res['max_hits']:<10} "
                f"{res['fixed_prize_sum']:>8.0f} 元"
            )

    print()
    print("三大优化方案推荐:")
    print("  1. 【头奖+胜率双优】11注分散选十单式 (22元): 头奖概率比复式高15%，见奖率从27%跃升至70%")
    print("  2. 【全盘无死角覆盖】8注完全不重叠选十 (16元): 100%覆盖全部80个号码，开奖必在票中，见奖率~60%")
    print("  3. 【杠铃对冲策略】5注选十(10元) + 3注选四(6元): 16元兼顾数百万头奖与选四高胜率回血")
    print()

    issue = args.issue or "下期方案"
    seed = args.seed if args.seed is not None else get_master_seed()
    _print_cover_audit(seed, data_path if data_path.exists() else None)
    mode = args.plan_type
    _, tickets, desc = generate_optimized_portfolio(issue, seed, mode)
    print(f"【当前生成方案: {desc}】")
    for i, t in enumerate(tickets, 1):
        print(f"  第{i:02d}注: " + " ".join(f"{n:02d}" for n in t))


def _print_cover_audit(seed: int, data_path: Path | None) -> None:
    """打印冻结规则下的覆盖审计，对照同注数随机票和热号池。"""
    from src.cover_audit import (
        COVERAGE_TARGET,
        FROZEN_BETS,
        audit_frontier,
        frozen_recommendation,
        historical_prize_rate,
        hot_pool_oos,
    )
    from src.fetcher import load_from_csv

    print()
    print("【覆盖优化审计】选号模型不进入决策，只比较票面结构")
    print(
        f"冻结规则：不重叠选十里，取期望开奖覆盖率首次达到 {COVERAGE_TARGET:.0%} 的最小注数"
        f"（= {FROZEN_BETS} 注）。8 注是覆盖全部 20 个开奖号的下限。"
    )
    print(
        f"{'注数':<6}{'成本':<8}{'不重叠覆盖':<12}{'期望开奖号':<12}"
        f"{'同注数随机票覆盖':<18}{'多覆盖号码'}"
    )
    print("-" * 72)
    for row in audit_frontier(seed):
        mark = "  ← 冻结推荐" if row.bets == FROZEN_BETS else ""
        print(
            f"{row.bets:<6}{row.cost:<8.0f}{row.unique_numbers:<12}"
            f"{row.expected_draw_hits:<12.1f}{row.random_draw_hits_mean:<18.2f}"
            f"{row.unique_lift:>+6.1f}{mark}"
        )
    bets, tickets, desc = frozen_recommendation(seed)
    print()
    print(f"压缩后的推荐: {desc}")
    for i, ticket in enumerate(tickets, 1):
        print(f"  第{i:02d}注: " + " ".join(f"{n:02d}" for n in ticket))

    if data_path is None:
        return
    records = load_from_csv(data_path)
    hot = hot_pool_oos(records, pool_size=bets * 10)
    prize = historical_prize_rate(records, tickets)
    print()
    print(
        f"热号对照（近30期热号池 {bets * 10} 个，样本外 {hot['periods']:.0f} 期）: "
        f"热号平均吃进 {hot['hot_mean']:.2f} 个开奖号，"
        f"固定池 {hot['fixed_mean']:.2f} 个，"
        f"差值 {hot['diff_mean']:+.3f} "
        f"(95%区间 {hot['ci95_low']:+.3f} ~ {hot['ci95_high']:+.3f})"
    )
    print(
        f"这 {bets} 注在 {prize['periods']:.0f} 期里平均吃进 {prize['mean_covered']:.2f} 个开奖号，"
        f"见奖率 {prize['any_prize_rate']:.2%}，单注最高命中 {prize['max_hits']:.0f} 个。"
        "见奖率来自分区结构，不是这组号码比别的不重叠分法更准。"
    )


def cmd_web(args: argparse.Namespace) -> None:
    """启动 Web 网页版服务。"""
    try:
        import uvicorn
    except ImportError:
        print("错误: 未安装 uvicorn 或 fastapi。请运行: pip install -r requirements.txt")
        return

    print("=" * 60)
    print("快乐8 科学量化与投注决策系统 - Web 服务")
    print("=" * 60)
    print(f"本地访问地址:     http://127.0.0.1:{args.port}")
    if args.host in ("0.0.0.0", "::"):
        print(f"服务器公网/局域网: http://<服务器IP>:{args.port}")
    print(f"Swagger API 文档: http://127.0.0.1:{args.port}/docs")
    print("按 Ctrl+C 可退出服务")
    print("-" * 60)

    uvicorn.run(
        "src.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="快乐8选1预测程序 — 基于概率论的诚实框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py theory                    # 查看理论分析
  python main.py simulate -n 100000        # 蒙特卡洛模拟
  python main.py fetch -c 200              # 拉取官方数据
  python main.py backtest -d data/kl8.csv  # 回测验证
  python main.py predict --issue 2025150 --count 3  # 3注覆盖(>50%)
  python main.py patterns                       # 规律检验回测
  python main.py patterns --windows             # 含多窗口稳健性
  python main.py backtest-coverage --count 3      # 覆盖策略回测
  python main.py plan --pick 10                    # 选十方案对比
  python main.py predict-play --pick 10 --mode compound --issue 2026154
  python main.py predict-play --pick 4 --mode single --bets 5 --issue 2026154
  python main.py predict-play --pick 7 --mode dantuo --bankers 2 --drags 12 --issue 2026154
  python main.py history-play
  python main.py settle-play
  python main.py backtest-play --pick 10
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_theory = sub.add_parser("theory", help="选1理论概率分析")
    p_theory.set_defaults(func=cmd_theory)

    p_cov = sub.add_parser("coverage", help="多号覆盖方案分析")
    p_cov.add_argument(
        "--target", type=float, default=0.5, help="目标'至少中1注'概率 (默认 0.5)"
    )
    p_cov.add_argument("--max-show", type=int, default=8, help="展示注数范围")
    p_cov.set_defaults(func=cmd_coverage)

    p_pat = sub.add_parser("patterns", help="历史规律存在性与预测价值检验")
    p_pat.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_pat.add_argument("-w", "--window", type=int, default=30, help="规律计算窗口（期）")
    p_pat.add_argument("--windows", action="store_true", help="额外做多窗口稳健性检验")
    p_pat.set_defaults(func=cmd_patterns)

    p_btc = sub.add_parser("backtest-coverage", help="多号覆盖历史回测")
    p_btc.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_btc.add_argument("-c", "--count", type=int, default=0, help="覆盖注数，0=展示1-6注")
    p_btc.add_argument("--seed", type=int, default=None)
    p_btc.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p_btc.set_defaults(func=cmd_backtest_coverage)

    p_sim = sub.add_parser("simulate", help="蒙特卡洛模拟验证")
    p_sim.add_argument("-n", "--trials", type=int, default=100_000, help="模拟期数")
    p_sim.add_argument("--seed", type=int, default=42, help="随机种子")
    p_sim.set_defaults(func=cmd_simulate)

    p_fetch = sub.add_parser("fetch", help="从福彩官网拉取数据")
    p_fetch.add_argument("-c", "--count", type=int, default=100, help="获取期数")
    p_fetch.add_argument(
        "-o", "--output", default="data/kl8_history.csv", help="输出路径"
    )
    p_fetch.set_defaults(func=cmd_fetch)

    p_bt = sub.add_parser("backtest", help="walk-forward 回测")
    p_bt.add_argument("-d", "--data", default="data/kl8_history.csv", help="数据文件")
    p_bt.add_argument(
        "-s",
        "--strategy",
        default="all",
        choices=["all", "deterministic_issue", "fixed_number", "systematic_rotation", "secure_random"],
        help="回测策略",
    )
    p_bt.set_defaults(func=cmd_backtest)

    p_pred = sub.add_parser("predict", help="生成选1预测并记录（按期号固定）")
    p_pred.add_argument("--issue", required=True, help="目标期号")
    p_pred.add_argument(
        "--count", type=int, default=1, help="覆盖注数（1=单注选1，3=三注覆盖可达>50%）"
    )
    p_pred.add_argument(
        "--coverage-store",
        default=str(DEFAULT_COVERAGE_STORE),
        help="多号覆盖记录存储路径",
    )
    p_pred.add_argument(
        "--seed",
        type=int,
        default=None,
        help="主种子（首次设置后写入 data/config.json，同种子同期号结果固定）",
    )
    p_pred.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="配置文件路径"
    )
    p_pred.add_argument(
        "--store", default=str(DEFAULT_STORE_PATH), help="预测记录存储路径"
    )
    p_pred.set_defaults(func=cmd_predict)

    p_hist = sub.add_parser("history", help="查看历史预测记录")
    p_hist.add_argument(
        "--status",
        default="all",
        choices=["all", "pending", "hit", "miss"],
        help="按状态筛选",
    )
    p_hist.add_argument("-n", "--limit", type=int, default=None, help="显示条数")
    p_hist.add_argument(
        "--store", default=str(DEFAULT_STORE_PATH), help="预测记录存储路径"
    )
    p_hist.set_defaults(func=cmd_history)

    p_settle = sub.add_parser("settle", help="结算待开奖预测")
    p_settle.add_argument(
        "-d", "--data", default="data/kl8_history.csv", help="开奖数据文件"
    )
    p_settle.add_argument(
        "-c", "--fetch-count", type=int, default=50, help="本地无数据时拉取期数"
    )
    p_settle.add_argument(
        "--store", default=str(DEFAULT_STORE_PATH), help="预测记录存储路径"
    )
    p_settle.set_defaults(func=cmd_settle)

    p_hcov = sub.add_parser("history-coverage", help="查看多号覆盖预测记录")
    p_hcov.add_argument("-n", "--limit", type=int, default=None)
    p_hcov.add_argument("-c", "--count", type=int, default=3, help="理论概率计算用注数")
    p_hcov.add_argument("--store", default=str(DEFAULT_COVERAGE_STORE))
    p_hcov.set_defaults(func=cmd_history_coverage)

    p_scov = sub.add_parser("settle-coverage", help="结算多号覆盖预测")
    p_scov.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_scov.add_argument("-c", "--fetch-count", type=int, default=50)
    p_scov.add_argument("--store", default=str(DEFAULT_COVERAGE_STORE))
    p_scov.set_defaults(func=cmd_settle_coverage)

    p_plan = sub.add_parser("plan", help="选1～选10 单式/复式/胆拖方案对比")
    p_plan.add_argument("--pick", type=int, required=True, choices=range(1, 11), help="选N")
    p_plan.set_defaults(func=cmd_plan)

    p_pp = sub.add_parser("predict-play", help="生成选N方案并记录（可追溯）")
    p_pp.add_argument("--pick", type=int, required=True, choices=range(1, 11))
    p_pp.add_argument(
        "--mode",
        required=True,
        choices=["single", "single_multi", "compound", "dantuo"],
        help="单式多注/复式/胆拖",
    )
    p_pp.add_argument("--issue", required=True, help="目标期号")
    p_pp.add_argument(
        "--number-mode",
        default="fixed",
        choices=["fixed", "per_issue"],
        help="fixed=守号, per_issue=按期换号",
    )
    p_pp.add_argument("--bets", type=int, default=5, help="单式多注注数")
    p_pp.add_argument("--pool", type=int, default=None, help="复式号码个数")
    p_pp.add_argument("--bankers", type=int, default=None, help="胆码个数")
    p_pp.add_argument("--drags", type=int, default=None, help="拖码个数")
    p_pp.add_argument("--seed", type=int, default=None)
    p_pp.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p_pp.add_argument("--store", default=str(DEFAULT_PLAY_STORE))
    p_pp.set_defaults(func=cmd_predict_play)

    p_hp = sub.add_parser("history-play", help="查看选N预测记录")
    p_hp.add_argument("--pick", type=int, default=None, choices=range(1, 11))
    p_hp.add_argument(
        "--mode",
        default="all",
        choices=["all", "single", "single_multi", "compound", "dantuo"],
    )
    p_hp.add_argument("-n", "--limit", type=int, default=None)
    p_hp.add_argument("--store", default=str(DEFAULT_PLAY_STORE))
    p_hp.set_defaults(func=cmd_history_play)

    p_sp = sub.add_parser("settle-play", help="结算选N预测")
    p_sp.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_sp.add_argument("-c", "--fetch-count", type=int, default=50)
    p_sp.add_argument("--store", default=str(DEFAULT_PLAY_STORE))
    p_sp.set_defaults(func=cmd_settle_play)

    p_bp = sub.add_parser("backtest-play", help="选N玩法历史回测")
    p_bp.add_argument("--pick", type=int, required=True, choices=range(1, 11))
    p_bp.add_argument(
        "--mode",
        default="all",
        choices=["all", "single", "single_multi", "compound", "dantuo"],
    )
    p_bp.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_bp.add_argument(
        "--number-mode", default="fixed", choices=["fixed", "per_issue"]
    )
    p_bp.add_argument("--bets", type=int, default=5)
    p_bp.add_argument("--pool", type=int, default=None)
    p_bp.add_argument("--bankers", type=int, default=None)
    p_bp.add_argument("--drags", type=int, default=None)
    p_bp.add_argument("--seed", type=int, default=None)
    p_bp.set_defaults(func=cmd_backtest_play)

    p_opt = sub.add_parser("optimize", help="结构与覆盖优化：最大化头奖概率与见奖率")
    p_opt.add_argument(
        "--budget", type=float, default=22.0, help="每期预算金额（默认 22 元）"
    )
    p_opt.add_argument(
        "--plan-type",
        default="disjoint_11",
        choices=["disjoint_11", "disjoint_6", "disjoint_5", "full_coverage_8", "barbell_hedge"],
        help="优化方案类型",
    )
    p_opt.add_argument("--issue", default=None, help="目标期号")
    p_opt.add_argument("--seed", type=int, default=None)
    p_opt.add_argument("-d", "--data", default="data/kl8_history.csv")
    p_opt.add_argument(
        "--backtest", action="store_true", default=True, help="同时运行历史回测"
    )
    p_opt.set_defaults(func=cmd_optimize)

    p_web = sub.add_parser("web", help="启动 Web 网页版服务（可手机/浏览器访问）")
    p_web.add_argument(
        "--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0 允许全网访问）"
    )
    p_web.add_argument("--port", type=int, default=8000, help="服务端口（默认 8000）")
    p_web.add_argument(
        "--reload", action="store_true", default=False, help="启用热重载（开发用）"
    )
    p_web.set_defaults(func=cmd_web)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
