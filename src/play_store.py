"""选1～选10 预测记录持久化与追溯。"""

from __future__ import annotations

import json
import uuid
import hashlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from src.fetcher import DrawRecord
from src.play_math import settle_tickets
from src.play_plans import NumberMode, PlayMode, PlayPlan
from src.storage import database


class PredictionStatus(str, Enum):
    PENDING = "pending"
    HIT = "hit"
    MISS = "miss"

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
    settlement_version: int = 0
    official_prizes_sha256: str | None = None
    prize_rules: str | None = None
    floating_top_hits: int | None = None
    prize_total: float | None = None
    prize_complete: bool | None = None
    prize_basis: str | None = None
    pool_metadata: dict | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        if self.pool_metadata is None:
            data.pop('pool_metadata')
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
            settlement_version=int(data.get('settlement_version',0)),
            official_prizes_sha256=data.get('official_prizes_sha256'),
            prize_rules=data.get('prize_rules'), floating_top_hits=data.get('floating_top_hits'),
            prize_total=data.get('prize_total'), prize_complete=data.get('prize_complete'), prize_basis=data.get('prize_basis'),
            pool_metadata=data.get('pool_metadata'),
        )

    def display_numbers(self) -> str:
        if self.mode in {PlayMode.SINGLE_MULTI.value, PlayMode.OPTIMIZED.value}:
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
    pending_cost: float
    settled_cost: float
    winning_plans: int
    top_plans: int
    settled_issues: int
    total_base_prize: float | None = None
    net_base: float | None = None
    incomplete_prize_plans: int = 0


def record_identity(record: PlayRecord) -> str:
    # Order of numbers/tickets does not change a purchased portfolio; repeated
    # tickets remain repeated because their cost/exposure is different.
    value = [record.issue, record.pick_n,
             sorted(sorted(t) for t in record.tickets), sorted(record.compound_numbers),
             sorted(record.bankers), sorted(record.drags)]
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def play_database(path: Path = DEFAULT_PLAY_STORE):
    db_path = path if path.suffix in {".db", ".sqlite3"} else path.with_suffix(".sqlite3")
    with database(db_path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS plays (id TEXT PRIMARY KEY, identity TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
        if not db.execute("SELECT 1 FROM metadata WHERE key='json_migrated'").fetchone():
            if path != db_path and path.exists():
                for item in json.loads(path.read_text(encoding="utf-8")):
                    record = PlayRecord.from_dict(item)
                    db.execute("INSERT OR IGNORE INTO plays VALUES (?,?,?)", (record.id, record_identity(record), json.dumps(record.to_dict(), ensure_ascii=False)))
            db.execute("INSERT INTO metadata VALUES ('json_migrated','1')")
        yield db


def load_play(path: Path = DEFAULT_PLAY_STORE) -> list[PlayRecord]:
    with play_database(path) as db:
        return [PlayRecord.from_dict(json.loads(row[0])) for row in db.execute("SELECT payload FROM plays ORDER BY rowid")]


def insert_play(record: PlayRecord, path: Path = DEFAULT_PLAY_STORE) -> PlaySaveResult:
    with play_database(path) as db:
        identity = record_identity(record)
        row = db.execute("SELECT payload FROM plays WHERE identity=?", (identity,)).fetchone()
        if row:
            return PlaySaveResult(PlayRecord.from_dict(json.loads(row[0])), False)
        db.execute("INSERT INTO plays VALUES (?,?,?)", (record.id, identity, json.dumps(record.to_dict(), ensure_ascii=False)))
    return PlaySaveResult(record, True)


def delete_play(record_id: str, path: Path = DEFAULT_PLAY_STORE) -> bool:
    with play_database(path) as db:
        return db.execute("DELETE FROM plays WHERE id=?", (record_id,)).rowcount > 0


def save_play(records: list[PlayRecord], path: Path = DEFAULT_PLAY_STORE) -> None:
    """Import/upsert records. Deletion must use delete_play, never a stale list."""
    with play_database(path) as db:
        for r in records:
            db.execute("INSERT INTO plays VALUES (?,?,?) ON CONFLICT(identity) DO NOTHING",
                       (r.id, record_identity(r), json.dumps(r.to_dict(), ensure_ascii=False)))


def save_play_plan(
    plan: PlayPlan, path: Path = DEFAULT_PLAY_STORE
) -> PlaySaveResult:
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
    return insert_play(record, path)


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


def _settle_records(
    draw_records: list[DrawRecord],
    records: list[PlayRecord],
    data: Path | None = None,
) -> tuple[int, int]:
    draw_map = {r.issue: r for r in draw_records}
    settled_count = 0

    for record in records:
        draw = draw_map.get(record.issue)
        if draw is None:
            continue
        from src.prizes import SETTLEMENT_VERSION, load_official_prizes
        official=load_official_prizes(data or Path('data'),record.issue,draw)
        official_sha=official['sha256'] if official else None
        if record.status != PredictionStatus.PENDING and record.settlement_version==SETTLEMENT_VERSION and record.official_prizes_sha256==official_sha:
            continue
        if record.draw_numbers is not None and record.draw_numbers!=draw.sorted_numbers():
            raise ValueError('已结算方案的开奖数据变化，拒绝覆盖')

        plan = _plan_from_record(record)
        result = settle_tickets(
            record.pick_n, draw.numbers, plan.expanded_tickets(),
            mixed=plan.mode == PlayMode.OPTIMIZED,
            issue=record.issue,
        )
        from src.recommendations import review_tickets
        review=review_tickets(plan.expanded_tickets(),draw.numbers,issue=record.issue,official=official)

        record.draw_numbers = draw.sorted_numbers()
        record.max_hits = result["max_hits"]
        record.top_hits = result["top_hits"]
        record.prize_fixed = review['summary']['fixed_prize']
        record.prize_tickets = result["prize_tickets"]
        record.hit_top = result["hit_top"]
        record.settlement_version=SETTLEMENT_VERSION;record.official_prizes_sha256=official_sha
        record.prize_rules=review['rules']['version'];record.prize_basis=review['prize_basis']
        record.floating_top_hits=review['summary']['floating_top_tickets']
        record.prize_total=review['summary']['total_prize'];record.prize_complete=review['summary']['prize_complete']
        record.settled_at = _now_iso()
        record.status = (
            PredictionStatus.HIT if result["hit_any"] else PredictionStatus.MISS
        )
        settled_count += 1

    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    return settled_count, pending


def settle_play_records(draw_records: list[DrawRecord], path: Path = DEFAULT_PLAY_STORE) -> tuple[int, int]:
    with play_database(path) as db:
        original=[json.loads(row[0]) for row in db.execute('SELECT payload FROM plays')]
        records = [PlayRecord.from_dict(row) for row in original]
        before={r['id']:r for r in original}
        db.execute('CREATE TABLE IF NOT EXISTS settlement_revisions (id TEXT PRIMARY KEY, record_id TEXT NOT NULL, payload TEXT NOT NULL)')
        result = _settle_records(draw_records, records, path.parent)
        for r in records:
            after=r.to_dict()
            if before[r.id].get('settled_at')!=after['settled_at'] or before[r.id].get('settlement_version',0)!=after['settlement_version'] or before[r.id].get('official_prizes_sha256')!=after['official_prizes_sha256']:
                revision={'record_id':r.id,'before':before[r.id],'after':after,'reason':'按期号奖表及官方基础奖额结算'}
                encoded=json.dumps(revision,sort_keys=True,ensure_ascii=False)
                db.execute('INSERT OR IGNORE INTO settlement_revisions VALUES (?,?,?)',(hashlib.sha256(encoded.encode()).hexdigest(),r.id,encoded))
            db.execute("UPDATE plays SET payload=? WHERE id=?", (json.dumps(after, ensure_ascii=False), r.id))
        return result


def summarize_play(records: list[PlayRecord]) -> PlaySummary:
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    settled = [r for r in records if r.status != PredictionStatus.PENDING]
    top_periods = len({r.issue for r in settled if r.hit_top})
    winners = [r for r in settled if r.hit_top or (r.prize_fixed or 0) > 0]
    any_prize = len({r.issue for r in winners})
    winning_plans = sum(
        1 for r in settled if r.hit_top or (r.prize_fixed or 0) > 0
    )
    incomplete=sum(r.prize_complete is not True for r in settled)
    base=None if incomplete else sum(r.prize_total or 0. for r in settled)
    return PlaySummary(
        total=len(records),
        pending=pending,
        settled=len(settled),
        top_periods=top_periods,
        any_prize_periods=any_prize,
        total_cost=sum(r.cost for r in records),
        total_fixed_prize=sum(r.prize_fixed or 0 for r in settled),
        max_hits_best=max((r.max_hits or 0 for r in settled), default=None),
        pending_cost=sum(r.cost for r in records if r.status == PredictionStatus.PENDING),
        settled_cost=sum(r.cost for r in settled),
        winning_plans=winning_plans, top_plans=sum(r.hit_top for r in settled),
        settled_issues=len({r.issue for r in settled}),
        total_base_prize=base,net_base=None if base is None else base-sum(r.cost for r in settled),
        incomplete_prize_plans=incomplete,
    )
