"""Durable bounded job queue with one evaluator across application processes."""
import fcntl
import json
import threading
import time
from pathlib import Path
from uuid import uuid4

from src.fetcher import load_from_csv
from src.storage import database, atomic_write
from .config import ResearchConfig
from .engine import evaluate
from .validation import calibrate, sensitivity


def connect(root):
    return database(root / "jobs.sqlite3")


def initialize(db):
    db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT, request TEXT, status TEXT, done INTEGER DEFAULT 0, total INTEGER DEFAULT 0, cancel INTEGER DEFAULT 0, created REAL, updated REAL, error TEXT)")


def create_job(root, data_path, kind, request):
    ResearchConfig(**request.get("config", {}))
    if kind not in {"evaluate", "sensitivity", "calibrate"}:
        raise ValueError("未知任务类型")
    if not 1 <= request.get("limit", 120) <= 2000:
        raise ValueError("回放期数须为1～2000")
    if kind == "calibrate" and (not 20 <= request.get("simulations", 200) <= 2000 or not 40 <= request.get("periods", 120) <= 500 or not 0 <= request.get("full_pipeline_runs", 5) <= 50):
        raise ValueError("校准参数超出范围")
    run_id, now = str(uuid4()), time.time()
    request = {**request, "data_path": str(data_path)}
    with connect(root) as db:
        initialize(db)
        if db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0] >= 10:
            raise ValueError("任务队列已满，请等待或取消已有任务")
        db.execute("INSERT INTO jobs (id,kind,request,status,created,updated) VALUES (?,?,?,'queued',?,?)",
                   (run_id, kind, json.dumps(request), now, now))
    return run_id


def list_jobs(root):
    with connect(root) as db:
        initialize(db)
        return [dict(r) for r in db.execute("SELECT id,kind,status,done,total,cancel,created,updated,error FROM jobs ORDER BY created DESC LIMIT 100")]


def get_job(root, run_id):
    with connect(root) as db:
        initialize(db)
        row = db.execute("SELECT id,kind,status,done,total,cancel,created,updated,error FROM jobs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None


def cancel_job(root, run_id):
    with connect(root) as db:
        initialize(db)
        return db.execute("UPDATE jobs SET cancel=1,updated=? WHERE id=? AND status IN ('queued','running')", (time.time(), run_id)).rowcount > 0


class JobCancelled(Exception):
    pass


def worker(root: Path, stop: threading.Event, *, exit_when_idle=False):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with connect(root) as db:
            initialize(db)
            db.execute("UPDATE jobs SET status='interrupted',error='服务重启中断，请重新提交',updated=? WHERE status='running'", (time.time(),))
        while not stop.is_set():
            with connect(root) as db:
                db.execute("UPDATE jobs SET status='cancelled',updated=? WHERE status='queued' AND cancel=1", (time.time(),))
                row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                if row:
                    db.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (time.time(), row["id"]))
            if not row:
                if exit_when_idle:
                    return
                stop.wait(1)
                continue
            def progress(done, total):
                with connect(root) as db:
                    cancelled = db.execute("SELECT cancel FROM jobs WHERE id=?", (row["id"],)).fetchone()[0]
                    db.execute("UPDATE jobs SET done=?,total=?,updated=? WHERE id=?", (done, total, time.time(), row["id"]))
                if stop.is_set() or cancelled:
                    raise JobCancelled()
            directory = root / row["id"]
            try:
                body = json.loads(row["request"])
                config = ResearchConfig(**body.get("config", {}))
                progress(0, body.get("limit", 120))
                records = load_from_csv(Path(body["data_path"]))
                if row["kind"] == "evaluate":
                    report = evaluate(records, config, output_dir=directory, limit=body.get("limit", 120), progress=progress)
                    (directory / "trace.jsonl").unlink()  # gzip export + indexed gzip rows remain.
                else:
                    directory.mkdir(parents=True, exist_ok=False)
                    if row["kind"] == "calibrate":
                        report = calibrate(config, body.get("simulations", 200), body.get("periods", 120), body.get("full_pipeline_runs", 5), progress)
                    else:
                        report = sensitivity(records, config, body.get("limit", 120), progress=progress)
                    atomic_write(directory / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
                progress(1, 1)
                status, error = "completed", None
            except JobCancelled:
                status, error = "cancelled", "用户取消或服务正在关闭；部分轨迹不用于推断"
            except Exception as exc:
                status, error = "failed", str(exc)[:1000]
            with connect(root) as db:
                db.execute("UPDATE jobs SET status=?,error=?,updated=? WHERE id=?", (status, error, time.time(), row["id"]))
