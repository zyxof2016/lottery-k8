"""Consistent backups, restore verification and scheduled publication."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

from src.storage import atomic_write, database


def now():
    return datetime.now(timezone.utc)


def alert(root, kind, message):
    with database(root / "operations.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS alerts (created TEXT, kind TEXT, message TEXT, resolved INTEGER DEFAULT 0)")
        if db.execute("SELECT 1 FROM alerts WHERE kind=? AND message=? AND resolved=0", (kind, str(message)[:1000])).fetchone():
            return
        db.execute("INSERT INTO alerts (created,kind,message) VALUES (?,?,?)", (now().isoformat(), kind, str(message)[:1000]))


def verify_tree(root, manifest):
    for name, sha in manifest.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"备份文件摘要错误: {name}")
        if path.suffix in {".sqlite3", ".db"}:
            with sqlite3.connect(path) as db:
                if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError(f"SQLite还原校验失败: {name}")


def restore(archive, target):
    if target.exists():
        raise ValueError("恢复目标必须为不存在的新目录")
    target.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target, filter="data")
    manifest = json.loads((target / "backup-manifest.json").read_text())
    verify_tree(target, manifest["files"])
    return manifest


def backup(data, destination, retention=14):
    destination.mkdir(parents=True, exist_ok=True)
    destination.chmod(0o700)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        snapshot = Path(temporary) / "snapshot"
        snapshot.mkdir()
        for source in sorted(data.rglob("*")):
            if not source.is_file() or source.is_symlink() or source.name.endswith(("-wal", "-shm", ".lock")):
                continue
            target = snapshot / source.relative_to(data)
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in {".sqlite3", ".db"}:
                with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as original, sqlite3.connect(target) as copied:
                    original.backup(copied)
            else:
                shutil.copyfile(source, target)
        manifest = {"created": now().isoformat(), "files": {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob("*") if p.is_file()}}
        atomic_write(snapshot / "backup-manifest.json", json.dumps(manifest))
        archive = Path(temporary) / "backup.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for path in snapshot.iterdir():
                tar.add(path, arcname=path.name)
        restored = Path(temporary) / "restore-test"
        restore(archive, restored)
        target = destination / ("data-" + now().strftime("%Y%m%dT%H%M%S%fZ") + ".tar.gz")
        os.replace(archive, target)
        target.chmod(0o600)
        status = {"created": manifest["created"], "archive": target.name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                  "restore_verified": True, "file_count": len(manifest["files"])}
        atomic_write(destination / "latest.json", json.dumps(status))
        for old in sorted(destination.glob("data-*.tar.gz"))[:-retention]:
            old.unlink()
        return status


def publication_tick(root):
    from src.fetcher import load_from_csv, data_quality
    from src.research.audit import aware_time, read_checked, publish_forecast
    from src.research.timestamp import stamp_file, verify_timestamp
    config_path = root / "automation.json"
    if not config_path.exists():
        return {"status": "unconfigured", "message": "尚无已冻结的确认日程"}
    config = json.loads(config_path.read_text())
    directory = root / config["registry"]
    if not directory.resolve().is_relative_to((root / "confirmations").resolve()):
        raise ValueError("确认目录须位于data/confirmations")
    protocol = read_checked(directory / "protocol.json")["payload"]
    if protocol.get("require_independent_timestamp") and verify_timestamp(directory / "protocol.json") is None:
        if now() >= aware_time(protocol["schedule"][0]["deadline"]):
            raise ValueError("协议缺少及时独立时间戳，拒绝继续")
        stamp_file(directory / "protocol.json")
    records = load_from_csv(root / "kl8_history.csv")
    published = []
    for row in protocol["schedule"]:
        deadline = aware_time(row["deadline"])
        path = directory / "publications" / f"{row['issue']}.json"
        if path.exists():
            if protocol.get("require_independent_timestamp") and verify_timestamp(path) is None:
                if now() >= deadline:
                    raise ValueError(f"{row['issue']} 独立时间戳缺失且已过期")
                stamp_file(path)
            continue
        if now() >= deadline:
            alert(root, "missing_publication", f"{row['issue']} 已过截止时间，禁止补发")
            continue
        if deadline - now() <= timedelta(minutes=config.get("lead_minutes", 60)):
            quality = data_quality(records)
            if quality["stale"] or quality["missing_issues"]:
                raise ValueError("开奖缓存过期或缺期，拒绝自动发布")
            if records[-1].issue >= row["issue"]:
                raise ValueError("目标期号已开奖，拒绝自动发布")
            # Do not skip an unobserved draw while claiming an up-to-date forecast.
            if row["issue"][:4] == records[-1].issue[:4] and int(row["issue"]) != int(records[-1].issue)+1:
                raise ValueError("目标期号不是缓存后的紧邻期，拒绝自动发布")
            publish_forecast(records, row["issue"], directory)
            published.append(row["issue"])
    return {"status": "ok", "published": published}


def research_trial_tick(root):
    """Keep a failed research job visible without interrupting the daily archive."""
    from src.trial_automation import trial_tick
    try:
        result = trial_tick(root)
    except Exception as exc:
        result = {'status': 'failed', 'research_only': True, 'error': str(exc)[:1000]}
    atomic_write(root / 'research-trials-status.json', json.dumps({'checked': now().isoformat(), **result}, ensure_ascii=False))
    if result['status'] in ('failed', 'partial', 'missed_cutoff'):
        alert(root, 'research_trial_publication', json.dumps(result, ensure_ascii=False))
    return result


def pool11_trial_tick(root, research_trials):
    from src.pool11_trial import publish
    try:
        result = publish(root) if research_trials.get('status') in ('frozen', 'already_frozen') else {
            'status': 'waiting_for_models', 'research_only': True}
    except Exception as exc:
        result = {'status': 'failed', 'research_only': True, 'error': str(exc)[:1000]}
    atomic_write(root / 'pool11-trial-status.json', json.dumps({'checked': now().isoformat(), **result}, ensure_ascii=False))
    if result['status'] in ('failed', 'missed_cutoff'):
        alert(root, 'pool11_trial_publication', json.dumps(result, ensure_ascii=False))
    return result


def jackpot_trial_tick(root, pool11_trial):
    from src.jackpot_trial import publish
    try:
        result = publish(root) if pool11_trial.get('status') in ('frozen', 'already_frozen') else {
            'status': 'waiting_for_pool11', 'research_only': True}
    except Exception as exc:
        result = {'status': 'failed', 'research_only': True, 'error': str(exc)[:1000]}
    atomic_write(root / 'jackpot-trial-status.json', json.dumps({'checked': now().isoformat(), **result}, ensure_ascii=False))
    if result['status'] in ('failed', 'missed_cutoff'):
        alert(root, 'jackpot_trial_publication', json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["backup", "restore", "sync", "tick", "monitor"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--destination", type=Path, default=Path("backups"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "backup":
            result = backup(args.data, args.destination)
        elif args.action == "restore":
            result = restore(args.archive, args.destination)
        elif args.action == "sync":
            from src.fetcher import sync_history
            from src.play_store import settle_play_records
            synced = sync_history(args.data / "kl8_history.csv")
            settled, pending = settle_play_records(synced["records"], args.data / "play_predictions.json")
            from src.recommendations import settle_archives
            reviewed = settle_archives(args.data, synced["records"])
            result = {"new_count": synced["new_count"], "quality": synced["quality"], "settled": settled, "pending": pending, "reviewed_archives": reviewed}
            try:
                from src.rank_coverage import cached
                result["rank_coverage_issues"] = len(cached(args.data)[0]["issues"])
            except (ValueError, KeyError, OSError) as exc:
                alert(args.data, "rank_coverage", str(exc))
        elif args.action == "tick":
            from src.recommendations import recommendation_tick
            recommendations = recommendation_tick(args.data)
            research_trials = research_trial_tick(args.data)
            pool11_trial = pool11_trial_tick(args.data, research_trials)
            jackpot_trial = jackpot_trial_tick(args.data, pool11_trial)
            result = {**publication_tick(args.data), "recommendations": recommendations, "research_trials": research_trials,
                      "pool11_trial": pool11_trial, "jackpot_trial": jackpot_trial}
            if recommendations.get("status") == "missed_cutoff":
                alert(args.data, "missing_recommendation", f"{recommendations['issue']} 已过操作截止且没有自动推荐留档，禁止补发")
            if recommendations.get('review_error'):
                alert(args.data, 'recommendation_review', recommendations['review_error'])
            for failed in recommendations.get("timestamps", {}).get("failed", []):
                alert(args.data, "recommendation_timestamp", failed)
        else:
            from src.fetcher import load_from_csv, data_quality
            quality = data_quality(load_from_csv(args.data / "kl8_history.csv"))
            latest = args.destination / "latest.json"
            if quality["stale"] or quality["missing_issues"]:
                alert(args.data, "data_stale", f"开奖缓存需更新: {quality}")
            backup_status = json.loads(latest.read_text()) if latest.exists() else None
            if not backup_status or now()-datetime.fromisoformat(backup_status["created"]) > timedelta(hours=36):
                alert(args.data, "backup_stale", "最近36小时没有已验证备份")
            result = {"status": "checked", "quality": quality, "backup": backup_status}
        if args.action in {"tick", "sync"}:
            atomic_write(args.data / (args.action + "-status.json"), json.dumps({"checked": now().isoformat(), **result}))
        print(json.dumps(result, ensure_ascii=False))
    except Exception as exc:
        alert(args.data, args.action + "_failure", str(exc))
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
