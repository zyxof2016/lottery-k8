"""开奖数据获取与本地缓存。"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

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
    if len(numbers) != 20:
        raise ValueError(f"期号 {issue} 开奖号码数量异常: {len(numbers)}")
    return DrawRecord(issue=issue, draw_date=draw_date, numbers=numbers)


def fetch_from_cwl(page_size: int = 100, issue: str | None = None) -> list[DrawRecord]:
    """从福彩官网拉取快乐8开奖数据。"""
    params: dict[str, str | int] = {"name": "kl8", "pageSize": page_size}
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
    return sorted(records, key=lambda r: r.issue)


def save_to_csv(records: Iterable[DrawRecord], path: Path) -> None:
    """保存开奖记录到 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["issue", "date", "numbers"])
        for record in records:
            nums = ",".join(str(n) for n in record.sorted_numbers())
            writer.writerow([record.issue, record.draw_date.isoformat(), nums])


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
