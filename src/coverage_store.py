"""多号覆盖预测记录持久化。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.fetcher import DrawRecord
from src.math_model import coverage_hit
from src.prediction_store import PredictionStatus
from src.stats import HypothesisTest, test_hit_rate


@dataclass
class CoverageRecord:
    id: str
    created_at: str
    issue: str
    numbers: list[int]
    pick_count: int
    strategy_name: str
    rationale: str
    status: PredictionStatus = PredictionStatus.PENDING
    hit_numbers: list[int] | None = None
    draw_numbers: list[int] | None = None
    settled_at: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> CoverageRecord:
        return cls(
            id=data["id"],
            created_at=data["created_at"],
            issue=data["issue"],
            numbers=[int(n) for n in data["numbers"]],
            pick_count=int(data["pick_count"]),
            strategy_name=data["strategy_name"],
            rationale=data["rationale"],
            status=PredictionStatus(data["status"]),
            hit_numbers=[int(n) for n in data["hit_numbers"]] if data.get("hit_numbers") else None,
            draw_numbers=[int(n) for n in data["draw_numbers"]] if data.get("draw_numbers") else None,
            settled_at=data.get("settled_at"),
        )


@dataclass
class CoverageSummary:
    total: int
    pending: int
    settled: int
    hits: int
    misses: int
    hit_rate: float | None
    pick_count: int | None
    hypothesis_test: HypothesisTest | None = None


DEFAULT_COVERAGE_STORE = Path("data/coverage_predictions.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_coverage(path: Path = DEFAULT_COVERAGE_STORE) -> list[CoverageRecord]:
    if not path.exists():
        return []
    return [CoverageRecord.from_dict(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def save_coverage(records: list[CoverageRecord], path: Path = DEFAULT_COVERAGE_STORE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@dataclass
class CoverageSaveResult:
    record: CoverageRecord
    is_new: bool


def save_coverage_prediction(
    issue: str,
    numbers: list[int],
    strategy_name: str,
    rationale: str,
    path: Path = DEFAULT_COVERAGE_STORE,
) -> CoverageSaveResult:
    records = load_coverage(path)
    existing = next((r for r in records if r.issue == issue), None)
    if existing is not None:
        return CoverageSaveResult(record=existing, is_new=False)

    record = CoverageRecord(
        id=str(uuid.uuid4()),
        created_at=_now_iso(),
        issue=issue,
        numbers=numbers,
        pick_count=len(numbers),
        strategy_name=strategy_name,
        rationale=rationale,
    )
    records.append(record)
    save_coverage(records, path)
    return CoverageSaveResult(record=record, is_new=True)


def settle_coverage(
    draw_records: list[DrawRecord],
    path: Path = DEFAULT_COVERAGE_STORE,
) -> tuple[int, int]:
    records = load_coverage(path)
    draw_map = {r.issue: r for r in draw_records}
    settled_count = 0

    for record in records:
        if record.status != PredictionStatus.PENDING:
            continue
        draw = draw_map.get(record.issue)
        if draw is None:
            continue

        record.draw_numbers = draw.sorted_numbers()
        record.hit_numbers = sorted(n for n in record.numbers if n in draw.numbers)
        record.settled_at = _now_iso()
        record.status = (
            PredictionStatus.HIT if coverage_hit(draw.numbers, record.numbers)
            else PredictionStatus.MISS
        )
        settled_count += 1

    save_coverage(records, path)
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    return settled_count, pending


def summarize_coverage(
    records: list[CoverageRecord],
    theoretical_rate: float | None = None,
) -> CoverageSummary:
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    hits = sum(1 for r in records if r.status == PredictionStatus.HIT)
    misses = sum(1 for r in records if r.status == PredictionStatus.MISS)
    settled = hits + misses
    hit_rate = hits / settled if settled > 0 else None
    pick_counts = {r.pick_count for r in records}
    pick_count = pick_counts.pop() if len(pick_counts) == 1 else None

    hypothesis = None
    if settled > 0 and theoretical_rate is not None:
        hypothesis = test_hit_rate(
            settled, hits, theoretical_rate=theoretical_rate, target_high=0.5
        )

    return CoverageSummary(
        total=len(records),
        pending=pending,
        settled=settled,
        hits=hits,
        misses=misses,
        hit_rate=hit_rate,
        pick_count=pick_count,
        hypothesis_test=hypothesis,
    )
