"""Validate explicit future issue/date evidence; no invented holiday calendar."""
import hashlib
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests


def verify_schedule_evidence(schedule):
    evidence = []
    cache = {}
    for row in schedule:
        url = row.get("official_url", "")
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in {"www.cwl.gov.cn", "www.szlottery.org", "www.swlc.net.cn", "www.gdfc.org.cn"} or parts.username or parts.port not in {None, 443}:
            raise ValueError("可信日程须引用允许的福彩机构HTTPS公告")
        if url not in cache:
            response = requests.get(url, timeout=15, allow_redirects=False)
            response.raise_for_status()
            if len(response.content) > 5_000_000:
                raise ValueError("官方日程证据超过大小上限")
            cache[url] = response.content
        raw = cache[url]
        sha = hashlib.sha256(raw).hexdigest()
        if sha != row.get("official_sha256"):
            raise ValueError("公告内容与预先登记摘要不匹配")
        from .audit import aware_time
        deadline = aware_time(row["deadline"]).astimezone(ZoneInfo("Asia/Shanghai"))
        text = raw.decode("utf-8", errors="replace")
        dates = (deadline.date().isoformat(), deadline.strftime("%Y年%m月%d日"), f"{deadline.year}年{deadline.month}月{deadline.day}日")
        if row["issue"] not in text or not any(d in text for d in dates):
            raise ValueError("官方公告必须明确含目标期号和对应日期")
        if deadline.hour >= 21:
            raise ValueError("可信发布截止须早于21:00，保留官方21:30开奖的时间余量")
        evidence.append({"issue": row["issue"], "official_url": url, "official_sha256": sha,
                         "deadline_policy": "before_21:00_Asia/Shanghai", "official_content": text})
    return evidence
