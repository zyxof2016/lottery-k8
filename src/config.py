"""程序配置持久化。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from src.storage import atomic_write

DEFAULT_CONFIG_PATH = Path("data/config.json")
DEFAULT_MASTER_SEED = 886688


@dataclass
class AppConfig:
    master_seed: int = DEFAULT_MASTER_SEED

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> AppConfig:
        return cls(master_seed=int(data.get("master_seed", DEFAULT_MASTER_SEED)))


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    if not path.exists():
        return AppConfig()
    return AppConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_config(config: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path,
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2),
    )


def get_master_seed(path: Path = DEFAULT_CONFIG_PATH) -> int:
    return load_config(path).master_seed


def set_master_seed(seed: int, path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    config = AppConfig(master_seed=seed)
    save_config(config, path)
    return config
