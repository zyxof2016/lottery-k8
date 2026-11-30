"""Computation routes for plans, records and backtests; read-only queries are served by Rust."""

from __future__ import annotations

import uuid
from typing import Any, Optional
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config import DEFAULT_CONFIG_PATH, get_master_seed, set_master_seed
from src.fetcher import (
    DEFAULT_DATA_PATH,
    DrawRecord,
    load_from_csv,
    sync_history, next_issue,
)
from src.optimizer import backtest_optimization_strategies, evaluate_structure_comparison
from src.play_backtest import walk_forward_play
from src.play_math import (
    BET_COST,
    max_disjoint_bets,
    settle_tickets,
    analyze_compound,
    analyze_dantuo,
    single_multi_top_prize_prob,
    validate_pick_n,
)
from src.play_plans import (
    NumberMode,
    PlayMode,
    generate_compound,
    generate_dantuo,
    generate_single_multi,
)
from src.probability import portfolio_probabilities
from src.play_store import (
    DEFAULT_PLAY_STORE,
    PlayRecord,
    load_play,
    insert_play, delete_play,
    settle_play_records,
)

router = APIRouter(prefix="/api")


class GeneratePlanRequest(BaseModel):
    pick_n: int = Field(default=10, ge=1, le=10, description="选N玩法 (1-10)")
    mode: str = Field(
        default="single_multi",
        description="玩法形态: single_multi(单式多注), compound(复式), dantuo(胆拖)",
    )
    number_mode: str = Field(
        default="fixed",
        description="选号模式: fixed(守号固定), per_issue(按期换号)",
    )
    issue: Optional[str] = Field(default=None, description="目标期号")
    bets: int = Field(default=5, ge=1, le=80, description="单式注数")
    pool_size: Optional[int] = Field(default=None, description="复式号码数")
    bankers: Optional[int] = Field(default=None, description="胆码数")
    drags: Optional[int] = Field(default=None, description="拖码数")
    auto_save: bool = Field(default=False, description="是否直接保存到方案库")
    selection_method: str = Field(default='legacy', description='legacy / prize_pool_v1（按玩法研究推荐）')


class SaveRecordRequest(BaseModel):
    issue: str
    pick_n: int = Field(..., ge=1, le=10)
    mode: str
    number_mode: str
    strategy_name: str
    rationale: str
    bet_count: int = Field(..., ge=1, le=10_000)
    cost: float = Field(..., gt=0, allow_inf_nan=False)
    top_prize_prob: float = Field(..., ge=0, le=1, allow_inf_nan=False)
    top_prize_odds: float = Field(..., gt=0, allow_inf_nan=False)
    tickets: list[list[int]] = Field(default_factory=list)
    compound_numbers: list[int] = Field(default_factory=list)
    bankers: list[int] = Field(default_factory=list)
    drags: list[int] = Field(default_factory=list)
    pool_metadata: Optional[dict[str, Any]] = None


class UpdateConfigRequest(BaseModel):
    master_seed: int = Field(..., description="新的主随机种子")


class CustomBacktestRequest(BaseModel):
    pick_n: int = Field(default=10, ge=1, le=10)
    mode: str = Field(default="single_multi")
    bets: int = Field(default=5)
    pool_size: Optional[int] = Field(default=None)
    bankers: Optional[int] = Field(default=None)
    drags: Optional[int] = Field(default=None)
    number_mode: str = Field(default="fixed")
    selection_method: str = Field(default='legacy')


def _get_draw_records() -> list[DrawRecord]:
    if not DEFAULT_DATA_PATH.exists():
        return []
    return load_from_csv(DEFAULT_DATA_PATH)


@router.post("/draws/sync")
def sync_draws(page_size: int = 100) -> dict[str, Any]:
    """
    在线从福彩官网同步最新开奖数据，自动写入 CSV 并执行自动结算。
    """
    try:
        synced = sync_history(DEFAULT_DATA_PATH, page_size)
        all_records, merged_count = synced["records"], synced["new_count"]

        # 自动对所有待结算的方案进行对奖
        settled_count, pending = settle_play_records(
            all_records, DEFAULT_PLAY_STORE
        )
        from src.recommendations import settle_archives
        reviewed = settle_archives(DEFAULT_DATA_PATH.parent, all_records)

        return {
            "success": True,
            "message": f"同步成功！新增 {merged_count} 期开奖，自动结算了 {settled_count} 个待开奖方案",
            "total_records": len(all_records),
            "new_count": merged_count,
            "settled_count": settled_count,
            "pending_count": pending,
            "reviewed_archives": reviewed,
            "data_quality": synced["quality"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"同步开奖失败: {e}")


@router.post("/plans/generate")
def generate_plan(req: GeneratePlanRequest) -> dict[str, Any]:
    """生成选号方案（单式多注 / 复式 / 胆拖）。"""
    draws = _get_draw_records()
    target_issue = req.issue or next_issue(draws)

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    try:
        n_mode = NumberMode(req.number_mode)
        if req.mode == "single_multi":
            bets = max(1, min(req.bets, max_disjoint_bets(req.pick_n)))
            plan = generate_single_multi(req.pick_n, target_issue, bets, master_seed, n_mode)
        elif req.mode == "compound":
            plan = generate_compound(req.pick_n, target_issue, req.pool_size or (req.pick_n + 1), master_seed, n_mode)
        elif req.mode == "dantuo":
            bankers = req.bankers or 1
            drags = req.drags or (req.pick_n - bankers + 2)
            plan = generate_dantuo(req.pick_n, target_issue, bankers, drags, master_seed, n_mode)
        else:
            raise ValueError(f"不支持的玩法形态: {req.mode}")

        pool_meta = None
        if req.selection_method == 'prize_pool_v1':
            from src.prize_pool import apply_prize_pool
            pool_meta = apply_prize_pool(plan, draws)
        elif req.selection_method != 'legacy':
            raise ValueError('未知的推荐取号方法')
        actual_tickets = plan.expanded_tickets()
        plan_dict = {
            "pick_n": plan.pick_n, "mode": plan.mode.value, "issue": plan.issue,
            "number_mode": plan.number_mode.value, "bet_count": plan.bet_count, "cost": plan.cost,
            "top_prize_prob": plan.top_prize_prob, "top_prize_odds": plan.top_prize_odds,
            "strategy_name": plan.strategy_name, "rationale": plan.rationale,
            # 复式/胆拖只预览前20注，完整票组由号码还原。
            "tickets": actual_tickets if req.mode == "single_multi" else actual_tickets[:20],
            "compound_numbers": plan.compound_numbers, "bankers": plan.bankers, "drags": plan.drags,
        }
        plan_dict['selection_method'] = req.selection_method
        if pool_meta is not None:
            from src.prize_pool import pool_evidence
            from src.compound_profile import profile
            plan_dict.update(pool_metadata=pool_meta, pool_evidence=pool_evidence(pool_meta),
                prize_pool_analysis=profile(plan.pick_n, pool_meta['pool_size'], target_issue))
        if req.mode == "compound":
            from src.compound_profile import profile
            analysis = profile(plan.pick_n, len(plan.compound_numbers), target_issue)
            plan_dict["compound_analysis"] = analysis
            probabilities = {key: analysis[key] for key in
                             ("top_prize", "any_prize", "expected_fixed_prize", "rules", "assumption")}
        else:
            probabilities = portfolio_probabilities(actual_tickets, req.pick_n, issue=target_issue)
        if req.mode in {"compound", "dantuo"}:
            p = plan.top_prize_prob
            probabilities["top_prize"] = {"value": p, "method": "exact_combinatorial", "bounds": [p, p]}
        plan_dict["probabilities"] = probabilities
        record_id = None
        if req.auto_save:
            record_id = _store_validated_record(SaveRecordRequest(**plan_dict), master_seed)

        plan_dict["saved_record_id"] = record_id
        plan_dict["master_seed"] = master_seed
        from src.recommendations import archive_interactive
        plan_dict["recommendation_archive"] = archive_interactive(DEFAULT_DATA_PATH.parent, plan_dict, draws)
        return {"success": True, "plan": plan_dict}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _get_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _same_json_values(received, expected):
    """Ignore JSON number spelling, while keeping booleans distinct from 0/1."""
    if type(expected) in (int, float):
        return type(received) in (int, float) and received == expected
    if isinstance(expected, dict):
        return (isinstance(received, dict) and received.keys() == expected.keys()
                and all(_same_json_values(received[k], v) for k, v in expected.items()))
    if isinstance(expected, (list, tuple)):
        return (isinstance(received, list) and len(received) == len(expected)
                and all(_same_json_values(a, b) for a, b in zip(received, expected)))
    return type(received) is type(expected) and received == expected


def _store_validated_record(req: SaveRecordRequest, master_seed: int) -> str:
    validate_pick_n(req.pick_n)
    mode = PlayMode(req.mode)
    number_mode = NumberMode(req.number_mode)
    if not req.issue.isdigit() or len(req.issue) != 7:
        raise ValueError("期号须为7位数字")
    if req.strategy_name.endswith(':prize_pool_v1') and req.pool_metadata is None:
        raise ValueError('按玩法研究推荐缺少训练证据，请重新生成')
    if req.pool_metadata is not None:
        from src.prize_pool import apply_prize_pool
        # Recompute from the same historical prefix before retaining model evidence.
        if mode == PlayMode.COMPOUND:
            expected = generate_compound(req.pick_n, req.issue, len(req.compound_numbers), master_seed, number_mode)
        elif mode == PlayMode.SINGLE_MULTI:
            expected = generate_single_multi(req.pick_n, req.issue, len(req.tickets), master_seed, number_mode)
        else:
            raise ValueError('该方案不支持按玩法推荐证据')
        meta = apply_prize_pool(expected, _get_draw_records())
        actual = sorted(req.compound_numbers) if mode == PlayMode.COMPOUND else req.tickets
        wanted = expected.compound_numbers if mode == PlayMode.COMPOUND else expected.tickets
        # JSON clients round-trip tuples as lists and 1.0 as 1. Compare values
        # after normalization, rather than their representation-dependent hash.
        if not _same_json_values(req.pool_metadata, meta) or actual != wanted or req.strategy_name != expected.strategy_name:
            raise ValueError('推荐号码或训练证据与历史前缀不一致，请重新生成')
    for numbers in [*req.tickets, req.compound_numbers, req.bankers, req.drags]:
        if len(numbers) != len(set(numbers)) or any(n < 1 or n > 80 for n in numbers):
            raise ValueError("号码须为1～80且同组内不得重复")
    tickets = req.tickets
    if mode == PlayMode.OPTIMIZED:
        raise ValueError("结构优化方案已停止手工生成，只能查看历史留档")
    if mode == PlayMode.SINGLE_MULTI:
        if not tickets or len(tickets) > 10_000:
            raise ValueError("票组须含1～10000注")
        settle_tickets(req.pick_n, set(range(1, 21)), tickets)
        bet_count = len(tickets)
        p_top = single_multi_top_prize_prob(req.pick_n, bet_count, tickets)
    elif mode == PlayMode.COMPOUND:
        analysis = analyze_compound(req.pick_n, len(req.compound_numbers))
        bet_count, p_top = analysis.bet_count, analysis.top_prize_prob
        tickets = []  # 由完整复式号码还原，避免把预览截断误作完整票组。
    else:
        if set(req.bankers) & set(req.drags):
            raise ValueError("胆码与拖码不能重叠")
        analysis = analyze_dantuo(req.pick_n, len(req.bankers), len(req.drags))
        bet_count, p_top = analysis.bet_count, analysis.top_prize_prob
        tickets = []
    record = PlayRecord(
        id=str(uuid.uuid4()), created_at=_get_now_iso(), issue=req.issue, pick_n=req.pick_n,
        mode=mode.value, number_mode=number_mode.value, master_seed=master_seed,
        strategy_name=req.strategy_name, rationale=req.rationale, bet_count=bet_count,
        cost=bet_count * BET_COST, top_prize_prob=p_top, top_prize_odds=1 / p_top,
        tickets=tickets, compound_numbers=req.compound_numbers if mode == PlayMode.COMPOUND else [],
        bankers=req.bankers if mode == PlayMode.DANTUO else [], drags=req.drags if mode == PlayMode.DANTUO else [],
        pool_metadata=req.pool_metadata)
    return insert_play(record, DEFAULT_PLAY_STORE).record.id


@router.post("/records")
def save_record(req: SaveRecordRequest) -> dict[str, Any]:
    """保存方案到方案库。"""
    try:
        rec_id = _store_validated_record(req, get_master_seed(DEFAULT_CONFIG_PATH))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    draws = _get_draw_records()
    settle_play_records(draws, DEFAULT_PLAY_STORE)
    from src.recommendations import archive_interactive
    saved = next(r for r in load_play(DEFAULT_PLAY_STORE) if r.id == rec_id)
    from src.prize_pool import pool_evidence
    archived = saved.to_dict()
    if saved.pool_metadata is not None:
        archived['pool_evidence'] = pool_evidence(saved.pool_metadata)
    archive_interactive(DEFAULT_DATA_PATH.parent, archived, draws)
    return {"success": True, "id": rec_id, "message": "方案已成功保存到您的方案库"}


@router.delete("/records/{record_id}")
def delete_record(record_id: str) -> dict[str, Any]:
    """删除方案库中的某条记录。"""
    if not delete_play(record_id, DEFAULT_PLAY_STORE):
        raise HTTPException(status_code=404, detail="未找到该记录")
    return {"success": True, "message": "记录已删除"}


@router.post("/records/settle")
def trigger_settle() -> dict[str, Any]:
    """一键开奖结算。"""
    draws = _get_draw_records()
    if not draws:
        raise HTTPException(
            status_code=400, detail="本地尚无开奖数据，请先同步开奖"
        )

    settled, pending = settle_play_records(draws, DEFAULT_PLAY_STORE)
    from src.recommendations import settle_archives
    reviewed = settle_archives(DEFAULT_DATA_PATH.parent, draws)
    return {
        "success": True,
        "settled_count": settled,
        "pending_count": pending,
        "reviewed_archives": reviewed,
        "message": f"结算完毕：新结算 {settled} 个方案，剩余待开奖 {pending} 个方案",
    }


@router.get("/backtest/optimization")
def get_optimization_backtest() -> dict[str, Any]:
    """运行三大投注结构优化方案历史回测对比。"""
    draws = _get_draw_records()
    if not draws:
        raise HTTPException(status_code=400, detail="暂无历史开奖数据可供回测")

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    return _optimization_cached(DEFAULT_DATA_PATH, DEFAULT_DATA_PATH.stat().st_mtime_ns, master_seed)


@lru_cache(maxsize=2)
def _optimization_cached(path, modified, master_seed):
    draws = load_from_csv(path)
    comparison = evaluate_structure_comparison(budget=22.0, master_seed=master_seed)
    bt_results = backtest_optimization_strategies(draws, master_seed)

    result = {
        "scope": "descriptive_historical_replay_not_confirmatory",
        "first_issue": draws[0].issue, "last_issue": draws[-1].issue,
        "comparison": {
            "budget": comparison.budget,
            "compound_jackpot_odds": comparison.compound_jackpot_odds,
            "optimized_jackpot_odds": comparison.optimized_jackpot_odds,
            "jackpot_boost_pct": comparison.jackpot_boost_pct,
            "compound_any_prize_prob": comparison.compound_any_prize_prob,
            "optimized_any_prize_prob": comparison.optimized_any_prize_prob,
            "any_prize_boost_pct": comparison.any_prize_boost_pct,
        },
        "backtest_results": bt_results,
    }
    # Rust serves this public descriptive result without starting the scientific
    # runtime. Data, seed, source and image changes invalidate it automatically.
    import hashlib, json, os
    from pathlib import Path
    from src.storage import atomic_write
    sources = ("src/optimizer.py", "src/probability.py", "src/play_math.py", "src/prizes.py", "src/strategies.py", "src/native.py", "Cargo.lock")
    epoch = {"history_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
             "master_seed": master_seed, "image_digest": os.environ.get("APP_IMAGE_DIGEST", "unrecorded_local_environment"),
             "sources": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources if Path(name).exists()}}
    try:
        atomic_write(Path("data/runtime-cache/optimization.json"), json.dumps({"epoch": epoch, "body": result}, ensure_ascii=False))
    except OSError:
        # A cache is optional; a full disk must not hide an already computed report.
        pass
    return result


@router.post("/backtest/custom")
def run_custom_backtest(req: CustomBacktestRequest) -> dict[str, Any]:
    """运行自选玩法的全周期历史回测。"""
    draws = _get_draw_records()
    if not draws:
        raise HTTPException(status_code=400, detail="暂无历史数据")

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    try:
        n_mode = NumberMode(req.number_mode)
        report = walk_forward_play(
            records=draws,
            pick_n=req.pick_n,
            mode=PlayMode(req.mode),
            master_seed=master_seed,
            number_mode=n_mode,
            bet_count=req.bets,
            pool_size=req.pool_size,
            banker_count=req.bankers,
            drag_count=req.drags,
            selection_method=req.selection_method,
        )

        return {
            "success": True,
            "report": {
                "pick_n": report.pick_n,
                "mode": report.mode,
                "total_draws": report.total_periods,
                "total_cost": report.total_cost,
                "total_fixed_prize": report.total_fixed_prize,
                "net_profit": report.net_fixed,
                "any_prize_periods": report.any_prize_periods,
                "any_prize_rate": report.any_prize_rate,
                "top_prize_periods": report.top_periods,
                "max_single_hits": report.max_hits_best,
                "first_issue": report.first_issue or draws[0].issue,
                "last_issue": report.last_issue or draws[-1].issue,
                "number_mode": n_mode.value,
                "compound_review": report.compound_review,
                "selection_method": req.selection_method,
                "recommendation_review": report.recommendation_review,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/config")
def update_config(req: UpdateConfigRequest) -> dict[str, Any]:
    """更新主随机种子。"""
    set_master_seed(req.master_seed, DEFAULT_CONFIG_PATH)
    return {
        "success": True,
        "master_seed": req.master_seed,
        "message": f"主种子已更新为 {req.master_seed}",
    }
