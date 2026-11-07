"""按期号与主种子确定性选号 — 不依赖历史开奖。"""

from __future__ import annotations

import hashlib


def deterministic_numbers(issue: str, master_seed: int, count: int) -> list[int]:
    """
    确定性生成 count 个不重复号码（用于多号覆盖）。

    通过 SHA256(seed:issue:index) 依次映射，跳过重复，保证可复现。
    """
    if count < 1 or count > 80:
        raise ValueError("号码数量必须在 1-80 之间")

    numbers: list[int] = []
    index = 0
    while len(numbers) < count:
        digest = hashlib.sha256(f"{master_seed}:{issue}:{index}".encode()).hexdigest()
        candidate = int(digest, 16) % 80 + 1
        if candidate not in numbers:
            numbers.append(candidate)
        index += 1
    return sorted(numbers)
