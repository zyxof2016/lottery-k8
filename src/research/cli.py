"""研究命令入口。"""
import csv
import json
from pathlib import Path

from src.fetcher import load_from_csv
from .audit import confirm, freeze_protocol, publish_forecast, verify_registry, write_new
from .config import ResearchConfig
from .engine import evaluate
from .pipeline import number_evidence
from .validation import calibrate, sensitivity, power_plan


def run(args):
    try:
        config = ResearchConfig(**json.loads(Path(args.config).read_text())) if getattr(args, "config", None) else ResearchConfig()
        action = args.research_action
        if action == "power":
            print(json.dumps(power_plan(effect=args.effect), ensure_ascii=False, indent=2))
            return
        if action == "stamp":
            from .timestamp import stamp_file
            print(json.dumps(stamp_file(Path(args.file)), ensure_ascii=False, indent=2))
            return
        if action == "inspect":
            with Path(args.trace).open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if row["forecast"]["issue"] == args.issue:
                        print(json.dumps(number_evidence(row["forecast"], args.variant, row["outcome"]["draw_numbers"]), ensure_ascii=False, indent=2))
                        return
            raise ValueError("轨迹中没有指定期号")
        if action == "verify":
            result = verify_registry(Path(args.registry))
            print(json.dumps({key: result[key] for key in ("planned", "published", "missing_issues", "audit_scope")}, ensure_ascii=False, indent=2))
            return
        records = load_from_csv(Path(args.data))
        if action in {"calibrate", "sensitivity"}:
            result = (calibrate(config, args.simulations, args.periods, args.full_pipeline_runs) if action == "calibrate" else sensitivity(records, config, args.limit))
            write_new(Path(args.output), result)
            print(f"验证报告已保存: {args.output}")
        elif action == "evaluate":
            report = evaluate(records, config, output_dir=Path(args.output), limit=args.limit)
            print(f"历史探索回放: {report['first_issue']}～{report['last_issue']}，{report['periods']}期")
            for name in report["strategies"]:
                row = report["statistics"]["comparisons"][f"{name}/pool_hit_lift"]
                print(f"{name:<30} Δ命中数={row['effect']:+.3f}  CI={row['ci95']}  Holm p={row['p_holm']}")
            print(f"报告与完整号码轨迹已保存: {args.output}")
        elif action == "freeze":
            with Path(args.schedule).open(encoding="utf-8", newline="") as handle:
                schedule = list(csv.DictReader(handle))
            result = freeze_protocol(records, config, schedule, Path(args.registry), trusted=args.trusted, meaningful_effect=args.effect)
            print(f"确认协议已冻结，摘要: {result['sha256']}")
            print("请将协议摘要保存到可独立核验的时间记录；本地文件不提供独立可信时间戳。")
        elif action == "publish":
            result = publish_forecast(records, args.issue, Path(args.registry))
            print(f"开奖前本地发布包已生成，摘要: {result['sha256']}")
        elif action == "confirm":
            report = confirm(records, Path(args.registry))
            result = write_new(Path(args.output), report)
            print(f"确认报告已保存: {args.output}，摘要: {result['sha256']}")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"研究操作失败: {exc}") from exc


def register_commands(subparsers):
    research = subparsers.add_parser("research", help="Top-K、融合消融、滚动OOS与确认审计")
    actions = research.add_subparsers(dest="research_action", required=True)
    for action in ("evaluate", "inspect", "freeze", "publish", "confirm", "verify", "calibrate", "sensitivity", "power", "stamp"):
        parser = actions.add_parser(action)
        parser.set_defaults(func=run)
        if action == "power":
            parser.add_argument("--effect", type=float, default=.2)
            continue
        if action == "stamp":
            parser.add_argument("--file", required=True)
            continue
        if action == "inspect":
            parser.add_argument("--trace", required=True)
            parser.add_argument("--issue", required=True)
            parser.add_argument("--variant", default="fusion_adaptive")
            continue
        if action != "verify":
            parser.add_argument("--data", default="data/kl8_history.csv")
        if action in {"evaluate", "freeze", "calibrate", "sensitivity"}:
            parser.add_argument("--config", help="ResearchConfig JSON，未提供则使用默认参数")
        if action in {"evaluate", "sensitivity"}:
            parser.add_argument("--output", required=True, help="新建输出目录，禁止覆盖")
            parser.add_argument("--limit", type=int, help="只回放warmup之后的前N期；仍属探索性")
        if action == "calibrate":
            parser.add_argument("--output", required=True)
            parser.add_argument("--simulations", type=int, default=200)
            parser.add_argument("--periods", type=int, default=120)
            parser.add_argument("--full-pipeline-runs", type=int, default=5)
        if action in {"freeze", "publish", "confirm", "verify"}:
            parser.add_argument("--registry", required=True, help="冻结协议目录")
        if action == "freeze":
            parser.add_argument("--schedule", required=True, help="CSV列issue,deadline，deadline必须含时区")
            parser.add_argument("--trusted", action="store_true", help="要求官方日程证据及RFC3161独立时间戳")
            parser.add_argument("--effect", type=float, default=.2, help="预先登记最小有意义的候选命中增量")
        if action == "publish":
            parser.add_argument("--issue", required=True)
        if action == "confirm":
            parser.add_argument("--output", required=True, help="不可覆盖的JSON确认报告")
