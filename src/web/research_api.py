"""研究报告入口。确认冻结与发布保留在CLI，避免网页误触研究协议。"""
import json
from pathlib import Path
import gzip
import sqlite3
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.fetcher import DEFAULT_DATA_PATH
from src.research.config import ResearchConfig
from src.research.pipeline import number_evidence
from src.research.jobs import create_job, cancel_job, get_job
from src.research.validation import power_plan

router = APIRouter(prefix="/api/research")
ARTIFACT_ROOT = Path("data/research_runs")
CONFIRMATION_ROOT = Path("data/confirmations")


class EvaluationRequest(BaseModel):
    config: dict = Field(default_factory=dict)
    limit: int = Field(default=120, ge=1, le=2000)
    kind: str = "evaluate"
    simulations: int = Field(default=200, ge=20, le=2000)
    periods: int = Field(default=120, ge=40, le=500)
    full_pipeline_runs: int = Field(default=5, ge=0, le=50)


@router.get("/config")
def defaults():
    return ResearchConfig().to_dict()


@router.get("/confirmations")
def confirmations():
    from src.research.audit import read_checked
    rows = []
    for path in sorted(CONFIRMATION_ROOT.glob("*/protocol.json")):
        try:
            protocol = read_checked(path)
            rows.append({"registry": path.parent.name, "protocol_sha256": protocol["sha256"],
                         "created_at": protocol["payload"]["created_at"], "planned": len(protocol["payload"]["schedule"]),
                         "published": len(list((path.parent / "publications").glob("*.json"))),
                         "audit_scope": protocol["payload"]["audit_scope"],
                         "adequately_planned_window": protocol["payload"].get("adequately_planned_window", False)})
        except (ValueError, KeyError, OSError):
            continue
    return rows


@router.get("/confirmations/{registry}/{artifact:path}")
def confirmation_artifact(registry: str, artifact: str):
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", registry) or not re.fullmatch(r"(?:protocol\.json|confirmation\.json|publications/\d{7}\.json)(?:\.tsr)?", artifact):
        raise HTTPException(404)
    path = CONFIRMATION_ROOT / registry / artifact
    if not path.is_file() or not path.resolve().is_relative_to(CONFIRMATION_ROOT.resolve()):
        raise HTTPException(404)
    return FileResponse(path, filename=path.name)


@router.post("/evaluate", status_code=202)
@router.post("/jobs", status_code=202)
def evaluate_request(request: EvaluationRequest):
    try:
        run_id = create_job(ARTIFACT_ROOT, DEFAULT_DATA_PATH, request.kind, request.model_dump(exclude={"kind"}))
        return {"run_id": run_id, "status": "queued"}
    except (ValueError, TypeError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{run_id}/cancel")
def cancel(run_id: UUID):
    return {"cancel_requested": cancel_job(ARTIFACT_ROOT, str(run_id))}


@router.get("/power")
def power(effect: float = .2, power: float = .8, comparisons: int = 163, design_effect: float = 1.):
    try:
        return power_plan(effect=effect, power=power, comparisons=comparisons, design_effect=design_effect)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/runs/{run_id}/numbers/{issue}")
def inspect_numbers(run_id: UUID, issue: str, variant: str = "fusion_adaptive"):
    job = get_job(ARTIFACT_ROOT, str(run_id))
    if job and job["status"] != "completed":
        raise HTTPException(409, "任务尚未成功完成")
    index = ARTIFACT_ROOT / str(run_id) / "trace-index.sqlite3"
    if index.exists():
        with sqlite3.connect(f"file:{index}?mode=ro", uri=True) as db:
            row = db.execute("SELECT payload FROM trace WHERE issue=?", (issue,)).fetchone()
        if not row:
            raise HTTPException(404, "期号不在研究轨迹中")
        return evidence_response(json.loads(gzip.decompress(row[0])), variant, issue)
    path = ARTIFACT_ROOT / str(run_id) / "trace.jsonl"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="研究轨迹不存在")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["forecast"]["issue"] == issue:
                return evidence_response(row, variant, issue)
    raise HTTPException(status_code=404, detail="期号不在研究轨迹中")


def evidence_response(row, variant, issue):
    try:
        return {"issue": issue, "variant": variant,
                "tickets": row["forecast"]["variants"][variant]["tickets"],
                "numbers": number_evidence(row["forecast"], variant, row["outcome"]["draw_numbers"])}
    except KeyError as exc:
        raise HTTPException(400, "未知消融策略") from exc
