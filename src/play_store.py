"""选1～选10 预测记录持久化与追溯。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.fetcher import DrawRecord
from src.play_math import settle_tickets
from src.play_plans import NumberMode, PlayMode, PlayPlan
from src.prediction_store import PredictionStatus

DEFAULT_PLAY_STORE = Path("data/play_predictions.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class PlayRecord:
    id: str
    created_at: str
    issue: str
    pick_n: int
    mode: str
    number_mode: str
    master_seed: int
    strategy_name: str
    rationale: str
    bet_count: int
    cost: float
    top_prize_prob: float
    top_prize_odds: float
    tickets: list[list[int]] = field(default_factory=list)
    compound_numbers: list[int] = field(default_factory=list)
    bankers: list[int] = field(default_factory=list)
    drags: list[int] = field(default_factory=list)
    status: PredictionStatus = PredictionStatus.PENDING
    max_hits: int | None = None
    prize_tickets: int | None = None
    top_hits: int | None = None
    prize_fixed: float | None = None
    hit_top: bool = False
    draw_numbers: list[int] | None = None
    settled_at: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PlayRecord:
        return cls(
            id=data["id"],
            created_at=data["created_at"],
            issue=data["issue"],
            pick_n=int(data["pick_n"]),
            mode=data["mode"],
            number_mode=data["number_mode"],
            master_seed=int(data["master_seed"]),
            strategy_name=data["strategy_name"],
            rationale=data["rationale"],
            bet_count=int(data["bet_count"]),
            cost=float(data["cost"]),
            top_prize_prob=float(data["top_prize_prob"]),
            top_prize_odds=float(data["top_prize_odds"]),
            tickets=data.get("tickets") or [],
            compound_numbers=data.get("compound_numbers") or [],
            bankers=data.get("bankers") or [],
            drags=data.get("drags") or [],
            status=PredictionStatus(data["status"]),
            max_hits=data.get("max_hits"),
            prize_tickets=data.get("prize_tickets"),
            top_hits=data.get("top_hits"),
            prize_fixed=data.get("prize_fixed"),
            hit_top=bool(data.get("hit_top", False)),
            draw_numbers=data.get("draw_numbers"),
            settled_at=data.get("settled_at"),
        )

    def display_numbers(self) -> str:
        if self.mode == PlayMode.SINGLE_MULTI.value:
            parts = [
                "[" + ",".join(f"{n:02d}" for n in t) + "]" for t in self.tickets
            ]
            return " ".join(parts)
        if self.mode == PlayMode.COMPOUND.value:
            return ",".join(f"{n:02d}" for n in self.compound_numbers)
        return (
            "胆:"
            + ",".join(f"{n:02d}" for n in self.bankers)
            + " 拖:"
            + ",".join(f"{n:02d}" for n in self.drags)
        )


@dataclass
class PlaySaveResult:
    record: PlayRecord
    is_new: bool


@dataclass
class PlaySummary:
    total: int
    pending: int
    settled: int
    top_periods: int
    any_prize_periods: int
    total_cost: float
    total_fixed_prize: float
    max_hits_best: int | None


def load_play(path: Path = DEFAULT_PLAY_STORE) -> list[PlayRecord]:
    if not path.exists():
        return []
    return [
        PlayRecord.from_dict(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def save_play(records: list[PlayRecord], path: Path = DEFAULT_PLAY_STORE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_play_plan(
    plan: PlayPlan, path: Path = DEFAULT_PLAY_STORE
) -> PlaySaveResult:
    records = load_play(path)
    key = (plan.issue, plan.pick_n, plan.mode.value, plan.strategy_name)
    existing = next(
        (
            r
            for r in records
            if (r.issue, r.pick_n, r.mode, r.strategy_name) == key
        ),
        None,
    )
    if existing is not None:
        return PlaySaveResult(record=existing, is_new=False)

    record = PlayRecord(
        id=str(uuid.uuid4()),
        created_at=_now_iso(),
        issue=plan.issue,
        pick_n=plan.pick_n,
        mode=plan.mode.value,
        number_mode=plan.number_mode.value,
        master_seed=plan.master_seed,
        strategy_name=plan.strategy_name,
        rationale=plan.rationale,
        bet_count=plan.bet_count,
        cost=plan.cost,
        top_prize_prob=plan.top_prize_prob,
        top_prize_odds=plan.top_prize_odds,
        tickets=plan.tickets,
        compound_numbers=plan.compound_numbers,
        bankers=plan.bankers,
        drags=plan.drags,
    )
    records.append(record)
    save_play(records, path)
    return PlaySaveResult(record=record, is_new=True)


def _plan_from_record(record: PlayRecord) -> PlayPlan:
    return PlayPlan(
        pick_n=record.pick_n,
        mode=PlayMode(record.mode),
        issue=record.issue,
        number_mode=NumberMode(record.number_mode),
        master_seed=record.master_seed,
        tickets=record.tickets,
        compound_numbers=record.compound_numbers,
        bankers=record.bankers,
        drags=record.drags,
        bet_count=record.bet_count,
        cost=record.cost,
        top_prize_prob=record.top_prize_prob,
        top_prize_odds=record.top_prize_odds,
        strategy_name=record.strategy_name,
        rationale=record.rationale,
    )


def settle_play_records(
    draw_records: list[DrawRecord],
    path: Path = DEFAULT_PLAY_STORE,
) -> tuple[int, int]:
    records = load_play(path)
    draw_map = {r.issue: r for r in draw_records}
    settled_count = 0

    for record in records:
        if record.status != PredictionStatus.PENDING:
            continue
        draw = draw_map.get(record.issue)
        if draw is None:
            continue

        plan = _plan_from_record(record)
        result = settle_tickets(record.pick_n, draw.numbers, plan.expanded_tickets())

        record.draw_numbers = draw.sorted_numbers()
        record.max_hits = result["max_hits"]
        record.top_hits = result["top_hits"]
        record.prize_fixed = result["prize_fixed"]
        record.prize_tickets = result["prize_tickets"]
        record.hit_top = result["hit_top"]
        record.settled_at = _now_iso()
        record.status = (
            PredictionStatus.HIT if result["hit_any"] else PredictionStatus.MISS
        )
        settled_count += 1

    save_play(records, path)
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    return settled_count, pending


def summarize_play(records: list[PlayRecord]) -> PlaySummary:
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    settled = [r for r in records if r.status != PredictionStatus.PENDING]
    top_periods = sum(1 for r in settled if r.hit_top)
    any_prize = sum(
        1 for r in settled if r.hit_top or (r.prize_fixed or 0) > 0
    )
    return PlaySummary(
        total=len(records),
        pending=pending,
        settled=len(settled),
        top_periods=top_periods,
        any_prize_periods=any_prize,
        total_cost=sum(r.cost for r in records),
        total_fixed_prize=sum(r.prize_fixed or 0 for r in settled),
        max_hits_best=max((r.max_hits or 0 for r in settled), default=None),
    )
