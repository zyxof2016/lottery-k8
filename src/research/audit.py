"""本地冻结、限时发布和不可覆盖审计包；不冒充独立可信时间戳。"""
import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.fetcher import DrawRecord
from .config import ResearchConfig
from .engine import ReportAccumulator, forecast_next, label_forecast, validate_history
from .pipeline import variant_names
from .timestamp import stamp_file, verify_timestamp
from .validation import power_plan

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def source_snapshot() -> dict:
    files = [PROJECT_ROOT / "main.py", PROJECT_ROOT / "requirements.txt", PROJECT_ROOT / "Cargo.toml", PROJECT_ROOT / "Cargo.lock",
             *sorted((PROJECT_ROOT / "rust").rglob("*.rs")), *sorted((PROJECT_ROOT / "src").rglob("*.py")),
             *sorted((PROJECT_ROOT / "scripts").rglob("*.py")),
             *sorted(PROJECT_ROOT.glob("requirements*.lock")), *sorted((PROJECT_ROOT / "src/research/trust").glob("*.pem")),
             *sorted((PROJECT_ROOT / "src/web/static").rglob("*"))]
    files = [path for path in files if path.is_file()]
    return {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def environment_snapshot() -> dict:
    from src import native
    return {"python": sys.version, "rust_kernels": native.backend_info(), "packages": dict(sorted((d.metadata["Name"].lower(), d.version) for d in importlib.metadata.distributions())),
            "image_digest": os.environ.get("APP_IMAGE_DIGEST", "unrecorded_local_environment")}


def history_digest(records: list[DrawRecord]) -> str:
    return digest([{"issue": r.issue, "date": r.draw_date.isoformat(), "numbers": sorted(r.numbers)} for r in records])


def aware_time(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("时间必须包含时区，例如2026-10-11T20:00:00+08:00")
    return result.astimezone(timezone.utc)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def write_new(path: Path, payload: dict):
    envelope = {"payload": payload, "sha256": digest(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(canonical(envelope))
            handle.flush()
            os.fsync(handle.fileno())
        # 硬链接创建目标是原子的，目标已存在则失败；不覆盖先前记录。
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return envelope


def read_checked(path: Path) -> dict:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    if digest(envelope["payload"]) != envelope["sha256"]:
        raise ValueError(f"审计内容摘要不匹配: {path.name}")
    return envelope


@contextmanager
def registry_lock(directory: Path):
    import fcntl
    with (directory / ".publish.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def freeze_protocol(records: list[DrawRecord], config: ResearchConfig, schedule: list[dict],
                    directory: Path, *, clock=utc_now, trusted: bool = False, meaningful_effect: float = .2) -> dict:
    validate_history(records)
    if len(records) < config.warmup or config.primary_variant not in variant_names():
        raise ValueError("历史不足或主比较策略无效")
    now = clock()
    if now.tzinfo is None or not schedule:
        raise ValueError("冻结需要含时区的当前时间及非空确认期日程")
    issues = [str(row["issue"]) for row in schedule]
    if issues != sorted(set(issues)) or any(not i.isdigit() or len(i) != 7 for i in issues):
        raise ValueError("确认期号须为严格递增的7位数字")
    if issues[0] <= records[-1].issue:
        raise ValueError("确认窗口不能包含已知开奖期号")
    deadlines = [aware_time(row["deadline"]) for row in schedule]
    if deadlines[0] <= now or any(a >= b for a, b in zip(deadlines, deadlines[1:])):
        raise ValueError("所有截止时间必须在未来且严格递增")
    payload = {"schema_version": 1, "created_at": now.isoformat(), "config": config.to_dict(),
               "schedule": [{"issue": i, "deadline": d.isoformat()} for i, d in zip(issues, deadlines)],
               "history_count": len(records), "history_last_issue": records[-1].issue,
               "history_sha256": history_digest(records), "source": source_snapshot(),
               "environment": environment_snapshot(), "variants": variant_names(),
               "primary_comparison": f"{config.primary_variant}/pool_hit_lift",
               "statistical_family": "all_variants_four_metrics_and_registered_paired_ablations",
               "stopping_rule": "evaluate_once_after_last_deadline_and_all_scheduled_draws_available",
               "audit_scope": "local_integrity_no_independent_timestamp",
               "deadline_source": "operator_supplied_schedule_not_independently_verified"}
    payload.update(require_independent_timestamp=trusted,
                   power_plan=power_plan(config.top_k, meaningful_effect),
                   adequately_planned_window=len(schedule) >= power_plan(config.top_k, meaningful_effect)["recommended_periods"],
                   schedule_evidence=[{k: row[k] for k in ("issue", "official_url", "official_sha256") if k in row} for row in schedule])
    if trusted:
        from .schedule import verify_schedule_evidence
        payload["schedule_evidence"] = verify_schedule_evidence(schedule)
        payload["deadline_source"] = "verified_official_schedule_evidence"
        payload["audit_scope"] = "rfc3161_independent_timestamp_and_local_hash_chain"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "publications").mkdir()
    envelope = write_new(directory / "protocol.json", payload)
    if trusted:
        stamp = stamp_file(directory / "protocol.json")
        if aware_time(stamp["signed_at"]) >= deadlines[0]:
            raise ValueError("冻结协议时间戳已超过首期截止时间，此协议不能用于确认")
    return envelope


def verify_registry(directory: Path, *, check_source: bool = True) -> dict:
    protocol = read_checked(directory / "protocol.json")
    payload = protocol["payload"]
    if check_source and payload["source"] != source_snapshot():
        raise ValueError("当前代码与冻结版本不同，请使用冻结代码，不能修改原确认协议")
    if check_source and payload["environment"] != environment_snapshot():
        raise ValueError("当前运行环境与冻结版本不同")
    schedule = {row["issue"]: row["deadline"] for row in payload["schedule"]}
    publications = []
    protocol_stamp = verify_timestamp(directory / "protocol.json") if payload.get("require_independent_timestamp") else None
    if payload.get("require_independent_timestamp") and (not protocol_stamp or aware_time(protocol_stamp["signed_at"]) >= aware_time(payload["schedule"][0]["deadline"])):
        raise ValueError("冻结协议缺少及时的独立时间戳；可重试 research stamp")
    timestamps = []
    previous = protocol["sha256"]
    previous_time = aware_time(payload["created_at"])
    for path in sorted((directory / "publications").glob("*.json")):
        publication = read_checked(path)
        row = publication["payload"]
        if row["issue"] not in schedule or path.stem != row["issue"]:
            raise ValueError("发布期号不在冻结日程内")
        if row["protocol_sha256"] != protocol["sha256"] or row["previous_sha256"] != previous:
            raise ValueError("发布摘要链不完整")
        issued = aware_time(row["published_at"])
        if row["deadline"] != schedule[row["issue"]] or not previous_time <= issued < aware_time(row["deadline"]):
            raise ValueError("发布时刻或截止时间不满足冻结协议")
        if payload.get("require_independent_timestamp"):
            stamp = verify_timestamp(path)
            if stamp is None or aware_time(stamp["signed_at"]) >= aware_time(row["deadline"]):
                raise ValueError(f"{row['issue']} 缺少开奖前独立时间戳；可重试 research stamp")
            timestamps.append(stamp)
        if row["forecast"]["issue"] != row["issue"] or row["forecast"]["data_cutoff"] >= row["issue"]:
            raise ValueError("预测期号不一致或存在前视数据")
        publications.append(publication)
        previous = publication["sha256"]
        previous_time = issued
    if (directory / "confirmation.json").exists():
        confirmed = read_checked(directory / "confirmation.json")["payload"]
        if confirmed["protocol_sha256"] != protocol["sha256"]:
            raise ValueError("确认报告不属于当前协议")
    return {"protocol": protocol, "publications": publications,
            "planned": len(schedule), "published": len(publications),
            "missing_issues": sorted(set(schedule) - {p["payload"]["issue"] for p in publications}),
            "audit_scope": payload["audit_scope"], "timestamps": timestamps,
            "independent_timestamp_verified": protocol_stamp is not None and len(timestamps) == len(publications)}


def verify_history(records: list[DrawRecord], protocol: dict):
    validate_history(records)
    count = protocol["history_count"]
    if len(records) < count or history_digest(records[:count]) != protocol["history_sha256"]:
        raise ValueError("开奖历史的冻结前缀被修改")


def publish_forecast(records: list[DrawRecord], issue: str, directory: Path, *, clock=utc_now) -> dict:
    with registry_lock(directory):
        registry = verify_registry(directory)
        protocol = registry["protocol"]
        verify_history(records, protocol["payload"])
        schedule = {row["issue"]: row["deadline"] for row in protocol["payload"]["schedule"]}
        if issue not in schedule:
            raise ValueError("目标期号不在冻结日程中")
        publications = registry["publications"]
        if publications and issue <= publications[-1]["payload"]["issue"]:
            raise ValueError("同一期不能重发，发布期号必须递增")
        deadline = aware_time(schedule[issue])
        now = clock()
        if now < aware_time(protocol["payload"]["created_at"]) or now >= deadline:
            raise ValueError("未到协议创建时间或已超过该期发布截止时间")
        config = ResearchConfig(**protocol["payload"]["config"])
        forecast = forecast_next(records, issue, config)
        published_at = clock()
        if published_at < now or published_at >= deadline:
            raise ValueError("计算完成时已超过截止时间，拒绝发布")
        payload = {"issue": issue, "published_at": published_at.isoformat(), "deadline": schedule[issue],
                   "protocol_sha256": protocol["sha256"],
                   "previous_sha256": publications[-1]["sha256"] if publications else protocol["sha256"],
                   "input_history_sha256": history_digest(records), "forecast": forecast}
        target = directory / "publications" / f"{issue}.json"
        result = write_new(target, payload)
        if protocol["payload"].get("require_independent_timestamp"):
            stamp = stamp_file(target)
            if aware_time(stamp["signed_at"]) >= deadline:
                raise ValueError("独立时间戳晚于截止时间，此期不可用于确认")
        return result


def confirm(records: list[DrawRecord], directory: Path, *, clock=utc_now) -> dict:
    with registry_lock(directory):
        return _confirm_locked(records, directory, clock=clock)


def _confirm_locked(records: list[DrawRecord], directory: Path, *, clock) -> dict:
    registry = verify_registry(directory)
    protocol = registry["protocol"]["payload"]
    verify_history(records, protocol)
    if clock() <= aware_time(protocol["schedule"][-1]["deadline"]):
        raise ValueError("确认窗口尚未结束，禁止提前进行确认检验")
    draw_map = {r.issue: r for r in records}
    if any(row["issue"] not in draw_map for row in protocol["schedule"]):
        raise ValueError("确认窗口尚有未获得的开奖结果")
    outcome_sha256 = history_digest([draw_map[row["issue"]] for row in protocol["schedule"]])
    for publication in registry["publications"]:
        row = publication["payload"]
        history = [r for r in records if r.issue < row["issue"]]
        if history_digest(history) != row["input_history_sha256"]:
            raise ValueError("发布时使用的开奖历史与当前历史不一致或不完整")
    saved = directory / "confirmation.json"
    if saved.exists():
        previous = read_checked(saved)["payload"]
        if (previous["outcomes_sha256"] != outcome_sha256
                or previous["protocol_sha256"] != registry["protocol"]["sha256"]):
            raise ValueError("确认后的开奖结果或协议被修改，拒绝重新检验")
        return previous["report"]
    config = ResearchConfig(**protocol["config"])
    accumulator = ReportAccumulator(config)
    for publication in registry["publications"]:
        row = publication["payload"]
        forecast = row["forecast"]
        accumulator.add(forecast, label_forecast(forecast, draw_map[row["issue"]], config))
    complete = not registry["missing_issues"]
    report = (accumulator.finish(("independently_timestamped_confirmation" if registry["independent_timestamp_verified"] else "locally_frozen_confirmation") if complete else "incomplete_confirmation_diagnostic_only")
              if accumulator.labels else {"mode": "no_publications", "periods": 0})
    report["audit"] = {"protocol_sha256": registry["protocol"]["sha256"],
                       "planned": registry["planned"], "published": registry["published"],
                       "missing_issues": registry["missing_issues"],
                       "complete_publication": complete,
                       "confirmed_at": clock().isoformat(), "outcomes_sha256": outcome_sha256,
                       "independent_timestamp_verified": registry["independent_timestamp_verified"],
                       "adequately_planned_window": protocol.get("adequately_planned_window", False),
                       "audit_scope": registry["audit_scope"]}
    write_new(saved, {"protocol_sha256": registry["protocol"]["sha256"],
                      "outcomes_sha256": outcome_sha256, "report": report})
    return report
