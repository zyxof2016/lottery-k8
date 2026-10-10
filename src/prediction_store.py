"""预测记录持久化与跟踪。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from src.fetcher import DrawRecord
from src.math_model import pick1_hit
from src.stats import HypothesisTest, test_hit_rate
from src.strategies import Prediction


class PredictionStatus(str, Enum):
    PENDING = "pending"
    HIT = "hit"
    MISS = "miss"


@dataclass
class PredictionRecord:
    """一条可跟踪的预测记录。"""

    id: str
    created_at: str
    issue: str
    number: int
    strategy_name: str
    rationale: str
    status: PredictionStatus = PredictionStatus.PENDING
    draw_numbers: list[int] | None = None
    settled_at: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PredictionRecord:
        return cls(
            id=data["id"],
            created_at=data["created_at"],
            issue=data["issue"],
            number=int(data["number"]),
            strategy_name=data["strategy_name"],
            rationale=data["rationale"],
            status=PredictionStatus(data["status"]),
            draw_numbers=data.get("draw_numbers"),
            settled_at=data.get("settled_at"),
        )


@dataclass
class TrackingSummary:
    total: int
    pending: int
    settled: int
    hits: int
    misses: int
    hit_rate: float | None
    hypothesis_test: HypothesisTest | None = None


DEFAULT_STORE_PATH = Path("data/predictions.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_records(path: Path = DEFAULT_STORE_PATH) -> list[PredictionRecord]:
    """加载全部预测记录。"""
    if not path.exists():
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    return [PredictionRecord.from_dict(item) for item in raw]


def save_records(records: list[PredictionRecord], path: Path = DEFAULT_STORE_PATH) -> None:
    """保存全部预测记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.to_dict() for record in records]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@dataclass
class SaveResult:
    record: PredictionRecord
    is_new: bool


def find_by_issue(
    issue: str, path: Path = DEFAULT_STORE_PATH
) -> PredictionRecord | None:
    """按期号查找已有预测记录。"""
    return next((r for r in load_records(path) if r.issue == issue), None)


def save_prediction(
    prediction: Prediction,
    path: Path = DEFAULT_STORE_PATH,
) -> SaveResult:
    """
    保存预测记录。同一期号已存在则直接返回原记录，不覆盖、不重新生成。
    """
    records = load_records(path)
    existing = next((r for r in records if r.issue == prediction.issue), None)
    if existing is not None:
        return SaveResult(record=existing, is_new=False)

    record = PredictionRecord(
        id=str(uuid.uuid4()),
        created_at=_now_iso(),
        issue=prediction.issue,
        number=prediction.number,
        strategy_name=prediction.strategy_name,
        rationale=prediction.rationale,
    )
    records.append(record)
    save_records(records, path)
    return SaveResult(record=record, is_new=True)


def append_prediction(
    prediction: Prediction,
    path: Path = DEFAULT_STORE_PATH,
) -> PredictionRecord:
    """兼容旧接口，返回保存后的记录。"""
    return save_prediction(prediction, path).record


def settle_records(
    draw_records: list[DrawRecord],
    path: Path = DEFAULT_STORE_PATH,
) -> tuple[int, int]:
    """
    用开奖数据结算待定期号的预测。

    返回 (新结算数, 仍待定期数)。
    """
    records = load_records(path)
    draw_map = {r.issue: r for r in draw_records}
    settled_count = 0

    for record in records:
        if record.status != PredictionStatus.PENDING:
            continue
        draw = draw_map.get(record.issue)
        if draw is None:
            continue

        record.draw_numbers = draw.sorted_numbers()
        record.settled_at = _now_iso()
        if pick1_hit(draw.numbers, record.number):
            record.status = PredictionStatus.HIT
        else:
            record.status = PredictionStatus.MISS
        settled_count += 1

    save_records(records, path)
    pending_count = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    return settled_count, pending_count


def filter_records(
    records: list[PredictionRecord],
    status: PredictionStatus | None = None,
    issue: str | None = None,
    limit: int | None = None,
) -> list[PredictionRecord]:
    """按条件筛选记录，默认按创建时间倒序。"""
    result = records
    if status is not None:
        result = [r for r in result if r.status == status]
    if issue is not None:
        result = [r for r in result if r.issue == issue]
    result = sorted(result, key=lambda r: r.created_at, reverse=True)
    if limit is not None:
        result = result[:limit]
    return result


def summarize(records: list[PredictionRecord]) -> TrackingSummary:
    """汇总跟踪统计。"""
    pending = sum(1 for r in records if r.status == PredictionStatus.PENDING)
    hits = sum(1 for r in records if r.status == PredictionStatus.HIT)
    misses = sum(1 for r in records if r.status == PredictionStatus.MISS)
    settled = hits + misses
    hit_rate = hits / settled if settled > 0 else None
    hypothesis = test_hit_rate(settled, hits) if settled > 0 else None

    return TrackingSummary(
        total=len(records),
        pending=pending,
        settled=settled,
        hits=hits,
        misses=misses,
        hit_rate=hit_rate,
        hypothesis_test=hypothesis,
    )
