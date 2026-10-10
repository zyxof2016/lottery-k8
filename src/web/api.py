"""Web API 路由与业务逻辑。"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config import DEFAULT_CONFIG_PATH, get_master_seed, set_master_seed
from src.fetcher import (
    DEFAULT_DATA_PATH,
    DrawRecord,
    fetch_from_cwl,
    load_from_csv,
    save_to_csv,
)
from src.optimizer import (
    backtest_optimization_strategies,
    evaluate_structure_comparison,
    generate_optimized_portfolio,
)
from src.play_backtest import walk_forward_play
from src.play_math import (
    BET_COST,
    expand_compound,
    expand_dantuo,
    max_disjoint_bets,
    settle_tickets,
    top_prize_prob,
)
from src.play_plans import (
    NumberMode,
    PlayMode,
    PlayPlan,
    generate_compound,
    generate_dantuo,
    generate_single_multi,
)
from src.play_store import (
    DEFAULT_PLAY_STORE,
    PlayRecord,
    load_play,
    save_play,
    settle_play_records,
    summarize_play,
)
from src.prediction_store import PredictionStatus

router = APIRouter(prefix="/api")


class GeneratePlanRequest(BaseModel):
    pick_n: int = Field(default=10, ge=1, le=10, description="选N玩法 (1-10)")
    mode: str = Field(
        default="single_multi",
        description="玩法形态: single_multi(单式多注), compound(复式), dantuo(胆拖), optimized(结构优化)",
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
    plan_type: Optional[str] = Field(
        default="disjoint_11",
        description="优化策略类型: disjoint_6 | disjoint_5 | disjoint_11 | full_coverage_8 | barbell_hedge",
    )
    auto_save: bool = Field(default=False, description="是否直接保存到方案库")


class SaveRecordRequest(BaseModel):
    issue: str
    pick_n: int
    mode: str
    number_mode: str
    strategy_name: str
    rationale: str
    bet_count: int
    cost: float
    top_prize_prob: float
    top_prize_odds: float
    tickets: list[list[int]] = Field(default_factory=list)
    compound_numbers: list[int] = Field(default_factory=list)
    bankers: list[int] = Field(default_factory=list)
    drags: list[int] = Field(default_factory=list)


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


def _get_draw_records() -> list[DrawRecord]:
    if not DEFAULT_DATA_PATH.exists():
        return []
    try:
        return load_from_csv(DEFAULT_DATA_PATH)
    except Exception:
        return []


def _next_issue(last_issue: str | None) -> str:
    if not last_issue:
        return "2026155"
    try:
        return str(int(last_issue) + 1)
    except ValueError:
        return last_issue + "_next"


@router.get("/overview")
def get_overview() -> dict[str, Any]:
    """系统概览数据：最新开奖、统计看板、默认期号。"""
    draws = _get_draw_records()
    last_draw = draws[-1] if draws else None

    next_iss = _next_issue(last_draw.issue if last_draw else None)

    records = load_play(DEFAULT_PLAY_STORE)
    summary = summarize_play(records)
    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)

    return {
        "latest_draw": (
            {
                "issue": last_draw.issue,
                "date": last_draw.draw_date.isoformat(),
                "numbers": last_draw.sorted_numbers(),
            }
            if last_draw
            else None
        ),
        "total_draws_cached": len(draws),
        "next_issue": next_iss,
        "master_seed": master_seed,
        "summary": {
            "total_plans": summary.total,
            "pending_plans": summary.pending,
            "settled_plans": summary.settled,
            "any_prize_periods": summary.any_prize_periods,
            "top_periods": summary.top_periods,
            "total_cost": summary.total_cost,
            "total_fixed_prize": summary.total_fixed_prize,
            "net_profit": summary.total_fixed_prize - summary.total_cost,
            "max_hits_best": summary.max_hits_best,
        },
    }


@router.get("/draws")
def list_draws(limit: int = 20) -> list[dict[str, Any]]:
    """获取最新开奖历史列表（倒序排列）。"""
    draws = _get_draw_records()
    selected = draws[-limit:] if len(draws) > limit else draws
    return [
        {
            "issue": r.issue,
            "date": r.draw_date.isoformat(),
            "numbers": r.sorted_numbers(),
        }
        for r in reversed(selected)
    ]


@router.post("/draws/sync")
def sync_draws(page_size: int = 100) -> dict[str, Any]:
    """
    在线从福彩官网同步最新开奖数据，自动写入 CSV 并执行自动结算。
    """
    try:
        new_records = fetch_from_cwl(page_size=page_size)
        if not new_records:
            return {"success": False, "message": "未能拉取到开奖数据"}

        existing = _get_draw_records()
        exist_map = {r.issue: r for r in existing}
        merged_count = 0
        for r in new_records:
            if r.issue not in exist_map:
                exist_map[r.issue] = r
                merged_count += 1

        all_records = sorted(exist_map.values(), key=lambda r: r.issue)
        save_to_csv(all_records, DEFAULT_DATA_PATH)

        # 自动对所有待结算的方案进行对奖
        settled_count, pending = settle_play_records(
            all_records, DEFAULT_PLAY_STORE
        )

        return {
            "success": True,
            "message": f"同步成功！新增 {merged_count} 期开奖，自动结算了 {settled_count} 个待开奖方案",
            "total_records": len(all_records),
            "new_count": merged_count,
            "settled_count": settled_count,
            "pending_count": pending,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"同步开奖失败: {e}")


@router.post("/plans/generate")
def generate_plan(req: GeneratePlanRequest) -> dict[str, Any]:
    """生成选号方案（单式多注 / 复式 / 胆拖 / 结构优化）。"""
    draws = _get_draw_records()
    last_issue = draws[-1].issue if draws else None
    target_issue = req.issue or _next_issue(last_issue)

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    n_mode = (
        NumberMode.FIXED
        if req.number_mode == "fixed"
        else NumberMode.PER_ISSUE
    )

    try:
        if req.mode == "optimized":
            # 结构优化方案
            plan_type, tickets, desc = generate_optimized_portfolio(
                target_issue, master_seed, req.plan_type or "disjoint_11"
            )
            cost = len(tickets) * BET_COST
            p_top = 1.0 - (1.0 - top_prize_prob(req.pick_n)) ** len(tickets)
            odds = 1.0 / p_top if p_top > 0 else 0

            plan_dict = {
                "pick_n": req.pick_n,
                "mode": "optimized",
                "plan_type": plan_type,
                "issue": target_issue,
                "number_mode": req.number_mode,
                "bet_count": len(tickets),
                "cost": cost,
                "top_prize_prob": p_top,
                "top_prize_odds": odds,
                "strategy_name": f"opt_{plan_type}",
                "rationale": desc,
                "tickets": tickets,
                "compound_numbers": [],
                "bankers": [],
                "drags": [],
            }
        elif req.mode == "single_multi":
            limit = max_disjoint_bets(req.pick_n)
            # 允许不超过80/pick_n
            bets = max(1, min(req.bets, limit))
            plan = generate_single_multi(
                req.pick_n, target_issue, bets, master_seed, n_mode
            )
            plan_dict = {
                "pick_n": plan.pick_n,
                "mode": plan.mode.value,
                "issue": plan.issue,
                "number_mode": plan.number_mode.value,
                "bet_count": plan.bet_count,
                "cost": plan.cost,
                "top_prize_prob": plan.top_prize_prob,
                "top_prize_odds": plan.top_prize_odds,
                "strategy_name": plan.strategy_name,
                "rationale": plan.rationale,
                "tickets": plan.tickets,
                "compound_numbers": [],
                "bankers": [],
                "drags": [],
            }
        elif req.mode == "compound":
            pool = req.pool_size or (req.pick_n + 1)
            plan = generate_compound(
                req.pick_n, target_issue, pool, master_seed, n_mode
            )
            plan_dict = {
                "pick_n": plan.pick_n,
                "mode": plan.mode.value,
                "issue": plan.issue,
                "number_mode": plan.number_mode.value,
                "bet_count": plan.bet_count,
                "cost": plan.cost,
                "top_prize_prob": plan.top_prize_prob,
                "top_prize_odds": plan.top_prize_odds,
                "strategy_name": plan.strategy_name,
                "rationale": plan.rationale,
                "tickets": plan.expanded_tickets()[:20],  # 最多预览前20注
                "compound_numbers": plan.compound_numbers,
                "bankers": [],
                "drags": [],
            }
        elif req.mode == "dantuo":
            b_cnt = req.bankers or 1
            d_cnt = req.drags or (req.pick_n - b_cnt + 2)
            plan = generate_dantuo(
                req.pick_n, target_issue, b_cnt, d_cnt, master_seed, n_mode
            )
            plan_dict = {
                "pick_n": plan.pick_n,
                "mode": plan.mode.value,
                "issue": plan.issue,
                "number_mode": plan.number_mode.value,
                "bet_count": plan.bet_count,
                "cost": plan.cost,
                "top_prize_prob": plan.top_prize_prob,
                "top_prize_odds": plan.top_prize_odds,
                "strategy_name": plan.strategy_name,
                "rationale": plan.rationale,
                "tickets": plan.expanded_tickets()[:20],
                "compound_numbers": [],
                "bankers": plan.bankers,
                "drags": plan.drags,
            }
        else:
            raise ValueError(f"不支持的玩法形态: {req.mode}")

        record_id = None
        if req.auto_save:
            record_id = str(uuid.uuid4())
            record = PlayRecord(
                id=record_id,
                created_at=_get_now_iso(),
                issue=plan_dict["issue"],
                pick_n=plan_dict["pick_n"],
                mode=plan_dict["mode"],
                number_mode=plan_dict["number_mode"],
                master_seed=master_seed,
                strategy_name=plan_dict["strategy_name"],
                rationale=plan_dict["rationale"],
                bet_count=plan_dict["bet_count"],
                cost=plan_dict["cost"],
                top_prize_prob=plan_dict["top_prize_prob"],
                top_prize_odds=plan_dict["top_prize_odds"],
                tickets=plan_dict["tickets"],
                compound_numbers=plan_dict["compound_numbers"],
                bankers=plan_dict["bankers"],
                drags=plan_dict["drags"],
                status=PredictionStatus.PENDING,
            )
            existing = load_play(DEFAULT_PLAY_STORE)
            existing.append(record)
            save_play(existing, DEFAULT_PLAY_STORE)

        plan_dict["saved_record_id"] = record_id
        return {"success": True, "plan": plan_dict}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _get_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@router.post("/records")
def save_record(req: SaveRecordRequest) -> dict[str, Any]:
    """保存方案到方案库。"""
    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    rec_id = str(uuid.uuid4())
    record = PlayRecord(
        id=rec_id,
        created_at=_get_now_iso(),
        issue=req.issue,
        pick_n=req.pick_n,
        mode=req.mode,
        number_mode=req.number_mode,
        master_seed=master_seed,
        strategy_name=req.strategy_name,
        rationale=req.rationale,
        bet_count=req.bet_count,
        cost=req.cost,
        top_prize_prob=req.top_prize_prob,
        top_prize_odds=req.top_prize_odds,
        tickets=req.tickets,
        compound_numbers=req.compound_numbers,
        bankers=req.bankers,
        drags=req.drags,
        status=PredictionStatus.PENDING,
    )

    records = load_play(DEFAULT_PLAY_STORE)
    records.append(record)
    save_play(records, DEFAULT_PLAY_STORE)

    # 尝试自动检查该期是否已开奖
    draws = _get_draw_records()
    settle_play_records(draws, DEFAULT_PLAY_STORE)

    return {"success": True, "id": rec_id, "message": "方案已成功保存到您的方案库"}


@router.get("/records")
def list_records(
    pick_n: Optional[int] = None, status: Optional[str] = None
) -> list[dict[str, Any]]:
    """获取方案库列表（倒序）。"""
    records = load_play(DEFAULT_PLAY_STORE)
    if pick_n is not None:
        records = [r for r in records if r.pick_n == pick_n]
    if status is not None:
        records = [r for r in records if r.status.value == status]

    records.sort(key=lambda r: r.created_at, reverse=True)
    return [r.to_dict() for r in records]


@router.delete("/records/{record_id}")
def delete_record(record_id: str) -> dict[str, Any]:
    """删除方案库中的某条记录。"""
    records = load_play(DEFAULT_PLAY_STORE)
    original_len = len(records)
    records = [r for r in records if r.id != record_id]
    if len(records) == original_len:
        raise HTTPException(status_code=404, detail="未找到该记录")
    save_play(records, DEFAULT_PLAY_STORE)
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
    return {
        "success": True,
        "settled_count": settled,
        "pending_count": pending,
        "message": f"结算完毕：新结算 {settled} 个方案，剩余待开奖 {pending} 个方案",
    }


@router.get("/summary")
def get_summary(pick_n: Optional[int] = None) -> dict[str, Any]:
    """获取方案盈亏汇总。"""
    records = load_play(DEFAULT_PLAY_STORE)
    if pick_n is not None:
        records = [r for r in records if r.pick_n == pick_n]
    summary = summarize_play(records)
    return {
        "total": summary.total,
        "pending": summary.pending,
        "settled": summary.settled,
        "top_periods": summary.top_periods,
        "any_prize_periods": summary.any_prize_periods,
        "win_rate": (
            (summary.any_prize_periods / summary.settled)
            if summary.settled > 0
            else 0.0
        ),
        "total_cost": summary.total_cost,
        "total_fixed_prize": summary.total_fixed_prize,
        "net_profit": summary.total_fixed_prize - summary.total_cost,
        "max_hits_best": summary.max_hits_best,
    }


@router.get("/backtest/optimization")
def get_optimization_backtest() -> dict[str, Any]:
    """运行三大投注结构优化方案历史回测对比。"""
    draws = _get_draw_records()
    if not draws:
        raise HTTPException(status_code=400, detail="暂无历史开奖数据可供回测")

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    comparison = evaluate_structure_comparison(budget=22.0)
    bt_results = backtest_optimization_strategies(draws, master_seed)

    return {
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


@router.post("/backtest/custom")
def run_custom_backtest(req: CustomBacktestRequest) -> dict[str, Any]:
    """运行自选玩法的全周期历史回测。"""
    draws = _get_draw_records()
    if not draws:
        raise HTTPException(status_code=400, detail="暂无历史数据")

    master_seed = get_master_seed(DEFAULT_CONFIG_PATH)
    n_mode = (
        NumberMode.FIXED
        if req.number_mode == "fixed"
        else NumberMode.PER_ISSUE
    )

    try:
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
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/config")
def get_config() -> dict[str, Any]:
    """获取当前主种子。"""
    seed = get_master_seed(DEFAULT_CONFIG_PATH)
    return {"master_seed": seed}


@router.post("/config")
def update_config(req: UpdateConfigRequest) -> dict[str, Any]:
    """更新主随机种子。"""
    set_master_seed(req.master_seed, DEFAULT_CONFIG_PATH)
    return {
        "success": True,
        "master_seed": req.master_seed,
        "message": f"主种子已更新为 {req.master_seed}",
    }
