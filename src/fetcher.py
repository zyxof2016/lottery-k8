"""开奖数据获取与本地缓存。"""

from __future__ import annotations

import csv
import io
import re
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable
from src.storage import atomic_write

import requests

CWL_API = (
    "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
)
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.cwl.gov.cn/",
}

DEFAULT_DATA_PATH = Path("data/kl8_history.csv")


@dataclass(frozen=True)
class DrawRecord:
    issue: str
    draw_date: date
    numbers: frozenset[int]

    def sorted_numbers(self) -> list[int]:
        return sorted(self.numbers)


def parse_draw_record(raw: dict) -> DrawRecord:
    """解析福彩官网返回的单期记录。"""
    issue = str(raw["code"])
    draw_date = date.fromisoformat(raw["date"][:10])
    numbers = frozenset(int(n) for n in raw["red"].split(","))
    if len(numbers) != 20 or any(n < 1 or n > 80 for n in numbers) or not re.fullmatch(r"\d{7}", issue):
        raise ValueError(f"期号 {issue} 开奖号码数量异常: {len(numbers)}")
    return DrawRecord(issue=issue, draw_date=draw_date, numbers=numbers)


def fetch_from_cwl(page_size: int = 100, issue: str | None = None, *, page: int = 1,
                   prize_cache: Path | None = None) -> list[DrawRecord]:
    """从福彩官网拉取快乐8开奖数据。"""
    params: dict[str, str | int] = {"name": "kl8", "pageSize": min(max(page_size, 1), 100), "pageNo": page, "systemType": "PC"}
    if issue:
        params["issueStart"] = issue
        params["issueEnd"] = issue

    response = requests.get(
        CWL_API, params=params, headers=DEFAULT_HEADERS, timeout=15
    )
    response.raise_for_status()
    payload = response.json()

    if payload.get("state") != 0:
        raise RuntimeError(f"API 返回异常: {payload}")

    records = [parse_draw_record(item) for item in payload["result"]]
    if prize_cache is not None:
        from src.prizes import cache_official_prizes
        for item in payload['result']:
            cache_official_prizes(item, prize_cache)
    return sorted(records, key=lambda r: r.issue)


def save_to_csv(records: Iterable[DrawRecord], path: Path) -> None:
    """保存开奖记录到 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = io.StringIO(newline="")
    writer = csv.writer(f)
    writer.writerow(["issue", "date", "numbers"])
    for record in records:
        nums = ",".join(str(n) for n in record.sorted_numbers())
        writer.writerow([record.issue, record.draw_date.isoformat(), nums])
    atomic_write(path, f.getvalue())


def load_from_csv(path: Path) -> list[DrawRecord]:
    """从 CSV 加载开奖记录。"""
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")

    records: list[DrawRecord] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            numbers = frozenset(int(n) for n in row["numbers"].split(","))
            records.append(
                DrawRecord(
                    issue=row["issue"],
                    draw_date=date.fromisoformat(row["date"]),
                    numbers=numbers,
                )
            )
    return sorted(records, key=lambda r: r.issue)


def data_quality(records: list[DrawRecord]) -> dict:
    """Issue gaps within each year; holiday dates are not assumed to be draws."""
    missing = []
    by_year: dict[str, set[int]] = {}
    issues = [r.issue for r in records]
    if issues != sorted(set(issues)) or any(a.draw_date > b.draw_date for a,b in zip(records, records[1:])):
        raise ValueError("期号须严格递增，日期不能倒序")
    for r in records:
        if len(r.numbers) != 20 or any(n < 1 or n > 80 for n in r.numbers) or not re.fullmatch(r"\d{7}", r.issue):
            raise ValueError(f"无效开奖记录: {r.issue}")
        by_year.setdefault(r.issue[:4], set()).add(int(r.issue[4:]))
    for year, indices in by_year.items():
        missing.extend(f"{year}{i:03d}" for i in range(min(indices), max(indices)) if i not in indices)
    latest = records[-1] if records else None
    age = (date.today() - latest.draw_date).days if latest else None
    return {"latest_date": latest.draw_date.isoformat() if latest else None,
            "age_days": age, "stale": age is None or age > 2,
            "missing_issues": missing, "complete_within_cached_range": not missing,
            "next_issue_verified": False,
            "next_issue_note": "下一期为推算值；保存或冻结前请核对官方期号与开奖日期"}


def next_issue(records: list[DrawRecord]) -> str:
    if not records:
        return f"{date.today().year}001"
    last = records[-1]
    if date.today().year > int(last.issue[:4]):
        return f"{date.today().year}001"
    return f"{int(last.issue) + 1:07d}"


def sync_history(path: Path = DEFAULT_DATA_PATH, page_size: int = 100) -> dict:
    """Paginate through the entire cached range; merge under a process lock."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = load_from_csv(path) if path.exists() else []
        merged = {r.issue: r for r in existing}
        earliest = existing[0].issue if existing else f"{date.today().year}001"
        seen_pages = set()
        fetched = 0
        for page in range(1, 101):
            rows = fetch_from_cwl(page_size, page=page, prize_cache=path.parent/'official_prizes')
            if not rows:
                break
            fingerprint = tuple(r.issue for r in rows)
            if fingerprint in seen_pages:
                raise ValueError("上游分页重复，拒绝不完整同步")
            seen_pages.add(fingerprint)
            for r in rows:
                if r.issue in merged and merged[r.issue] != r:
                    raise ValueError(f"官方结果与已有缓存冲突: {r.issue}，需人工核验")
                merged[r.issue] = r
            fetched += len(rows)
            if rows[0].issue <= earliest:
                break
        else:
            raise ValueError("超过100页同步上限")
        if fetched == 0:
            raise ValueError("官方数据源未返回开奖记录")
        records = sorted(merged.values(), key=lambda r: r.issue)
        quality = data_quality(records)
        if quality["missing_issues"]:
            raise ValueError(f"同步后仍有期号缺口: {quality['missing_issues'][:10]}")
        save_to_csv(records, path)
        return {"records": records, "new_count": len(records) - len(existing), "quality": quality}


def save_json_cache(records: list[DrawRecord], path: Path) -> None:
    """JSON 格式缓存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "issue": r.issue,
            "date": r.draw_date.isoformat(),
            "numbers": r.sorted_numbers(),
        }
        for r in records
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
