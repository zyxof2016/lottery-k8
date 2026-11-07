#!/usr/bin/env python3
"""快乐8 选号、留档与复盘系统 — 命令行入口。

生成方案、方案库、结算和回测都在网页中完成；命令行只负责拉取数据、启动服务和研究协议。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.fetcher import fetch_from_cwl, save_to_csv


def cmd_fetch(args: argparse.Namespace) -> None:
    """拉取官方开奖数据。"""
    output = Path(args.output)
    try:
        records = fetch_from_cwl(page_size=args.count)
        save_to_csv(records, output)
        print(f"成功获取 {len(records)} 期数据，已保存至 {output}")
    except Exception as exc:
        print(f"拉取失败: {exc}", file=sys.stderr)
        print("提示: 福彩官网可能有访问限制，可手动整理 CSV 后放到输出路径。", file=sys.stderr)
        sys.exit(1)


def cmd_web(args: argparse.Namespace) -> None:
    """启动 Web 服务（Rust 进程，Python 仅作为其计算进程）。"""
    import os
    root = Path(__file__).resolve().parent
    binaries = [b for b in (root / "lottery-server", root / "target/release/lottery-server") if b.is_file()]
    if not binaries:
        print("错误: 未找到 lottery-server。请先运行: cargo build --release --locked")
        sys.exit(1)
    binary = max(binaries, key=lambda b: b.stat().st_mtime)
    os.environ["LOTTERY_BIND"] = f"{args.host}:{args.port}"
    os.environ.setdefault("LOTTERY_PYTHON", sys.executable)
    os.execv(str(binary), [str(binary)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="快乐8 选号、留档与复盘系统 — 基于概率论的诚实框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py fetch -c 200                      # 拉取官方数据
  python main.py web --port 8000                   # 启动网页（生成、保存、结算、复盘）
  python main.py research --help                   # 研究协议：评估、冻结、发布
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="从福彩官网拉取数据")
    p_fetch.add_argument("-c", "--count", type=int, default=100, help="获取期数")
    p_fetch.add_argument(
        "-o", "--output", default="data/kl8_history.csv", help="输出路径"
    )
    p_fetch.set_defaults(func=cmd_fetch)

    p_web = sub.add_parser("web", help="启动 Web 网页版服务（可手机/浏览器访问）")
    p_web.add_argument(
        "--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0 允许全网访问）"
    )
    p_web.add_argument("--port", type=int, default=8000, help="服务端口（默认 8000）")
    p_web.set_defaults(func=cmd_web)

    from src.research.cli import register_commands
    register_commands(sub)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
