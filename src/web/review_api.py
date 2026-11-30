"""Per-issue operational archives, kept distinct from exploratory OOS reports."""
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from src.recommendations import issue_detail, issue_index
from src.research.audit import read_checked

router = APIRouter(prefix="/api/recommendations")
DATA_ROOT = Path("data")
COMPLEMENTARITY_REPORT = Path(__file__).parent / 'static/research/complementarity-v1.json'
POOL11_REPORT = Path(__file__).parent / 'static/research/pool11-coverage-v1.json'
PAIRWISE_REPORT = Path(__file__).parent / 'static/research/pairwise-rank-v1.json'
COVER_REPORT = Path(__file__).parent / 'static/research/cover-rank-v1.json'


@router.get('/jackpot-trial')
def jackpot_trial(limit: int = Query(30, ge=1, le=120)):
    from src.jackpot_trial import review, STUDY
    from src.jackpot_review import ticket_review
    from src.jackpot_diagnostics import deep_review
    try:
        report = review(DATA_ROOT, limit)
        reviewed = ticket_review(report, DATA_ROOT)
        splits = {period['issue']: {row['key']: row['prize_split'] for row in period['rows']}
                  for period in reviewed['periods']}
        return {**report, 'study': read_checked(STUDY), 'ticket_review': reviewed,
                'deep_review': deep_review(report, splits)}
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise HTTPException(409, '选十头奖试验的来源、票组或签署校验失败') from exc


@router.get('/jackpot-trial/files/{name}')
def jackpot_trial_file(name: str):
    from src.jackpot_trial import directory
    if not re.fullmatch(r'(?:protocol|\d{7})\.json(?:\.tsr|\.publication-order\.tsr)?', name):
        raise HTTPException(404)
    path = directory(DATA_ROOT) / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=name)


@router.get('/pool11-trial')
def pool11_trial(limit: int = Query(30, ge=1, le=120)):
    from src.pool11_trial import review
    try:
        return review(DATA_ROOT, limit)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise HTTPException(409, '11号事前试验的来源、票组或签署校验失败') from exc


@router.get('/pool11-trial/files/{name}')
def pool11_trial_file(name: str):
    from src.pool11_trial import directory
    if not re.fullmatch(r'(?:protocol|\d{7})\.json(?:\.tsr|\.publication-order\.tsr)?', name):
        raise HTTPException(404)
    path = directory(DATA_ROOT) / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=name)


@router.get('/pool11-coverage')
def pool11_coverage_report():
    if not POOL11_REPORT.exists():
        return {'available': False}
    try:
        return {'available': True, **read_checked(POOL11_REPORT)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '11号池覆盖评估校验失败') from exc


@router.get('/coverage-targets')
def coverage_targets():
    from src.coverage_targets import coverage_target_report
    return coverage_target_report()


@router.get('/complementarity')
def complementarity_report():
    if not COMPLEMENTARITY_REPORT.exists():
        return {'available': False}
    try:
        return {'available': True, **read_checked(COMPLEMENTARITY_REPORT)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '互补补号评估校验失败') from exc


@router.get('/live-review')
def live_review(limit: int = Query(30, ge=1, le=120)):
    from src.live_review import daily_ledger, ledger_digest
    try:
        report = daily_ledger(DATA_ROOT, limit)
        return {**report, 'content_sha256': ledger_digest(report)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '实际冻结复盘校验失败') from exc


@router.get('/prospective-review')
def prospective_review(limit: int = Query(30, ge=1, le=120),
                       compact: bool = Query(False),
                       detail_issue: str | None = Query(None, pattern=r'^\d{7}$')):
    from src.prospective_review import prospective_review as report
    from src.model_calibration import calibration_review
    from src.review_window import review_window
    from src.coverage_pairs import coverage_pair_review
    try:
        result = report(DATA_ROOT, limit)
        calibration = calibration_review(result)
        complete = {**result, 'calibration': calibration, 'review_window': review_window(result, calibration, limit),
                    'coverage_audit': coverage_pair_review(result)}
        if compact:
            from src.report_delivery import selected_period_view
            return selected_period_view(complete, detail_issue)
        return complete
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise HTTPException(409, '事前研究试验的来源、票组或签署校验失败') from exc


@router.get('/prospective-review/files/{name}')
def prospective_file(name: str):
    from src.prospective_review import trial_files
    if not re.fullmatch(r'[a-f0-9]{64}(?:\.tsr)?', name):
        raise HTTPException(404)
    sha = name.removesuffix('.tsr')
    try:
        for path in trial_files(DATA_ROOT):
            if read_checked(path)['sha256'] == sha:
                target = path.with_suffix(path.suffix + '.tsr') if name.endswith('.tsr') else path
                if target.is_file():
                    return FileResponse(target, filename=target.name)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '事前研究原始文件校验失败') from exc
    raise HTTPException(404)


@router.get('/cross-pool')
def cross_pool_report():
    path=DATA_ROOT/'cross_pool/report-v1.json'
    if not path.exists():return {'available':False}
    try:return {'available':True,**read_checked(path)}
    except (ValueError,KeyError,OSError) as exc:
        raise HTTPException(409,'多池交叉验证报告校验失败') from exc


@router.get('/cross-pool/files/{name}')
def cross_pool_artifact(name: str):
    if name not in ('report-v1.json','report-v1.json.tsr','trace-v1.jsonl.gz'):raise HTTPException(404)
    path=DATA_ROOT/'cross_pool'/name
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,filename=name)


@router.get('/rank-focus')
def rank_focus_report():
    path=DATA_ROOT/'rank_focus/report-v1.json'
    if not path.exists(): return {'available':False}
    try:
        return {'available':True,**read_checked(path)}
    except (ValueError,KeyError,OSError) as exc:
        raise HTTPException(409,'排名质量报告校验失败') from exc


@router.get('/rank-focus/files/{name}')
def rank_focus_artifact(name: str):
    if name not in ('report-v1.json','report-v1.json.tsr','trace-v1.jsonl.gz'):
        raise HTTPException(404)
    path=DATA_ROOT/'rank_focus'/name
    if not path.is_file(): raise HTTPException(404)
    return FileResponse(path,filename=name)


@router.get('/pool-coverage')
def pool_coverage_report():
    path=DATA_ROOT/'pool_coverage/report-v1.json'
    if not path.exists():
        return {'available':False}
    try:
        return {'available':True,**read_checked(path)}
    except (ValueError,KeyError,OSError) as exc:
        raise HTTPException(409,'小池围选报告校验失败') from exc


@router.get("/efficiency")
def efficiency_report():
    path = next((DATA_ROOT/f'efficiency/report-v{v}.json' for v in (3,2,1)
                 if (DATA_ROOT/f'efficiency/report-v{v}.json').exists()), DATA_ROOT/'efficiency/report-v3.json')
    if not path.exists():
        return {'available': False}
    try:
        return {'available': True, **read_checked(path)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '覆盖效率报告校验失败') from exc


@router.get('/rank-coverage')
def rank_coverage_overview():
    from src.rank_coverage import overview
    try:
        return overview(DATA_ROOT)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '排序覆盖数据无法生成，请检查开奖缓存') from exc


@router.get('/pairwise-rank')
def pairwise_rank_report():
    if not PAIRWISE_REPORT.is_file():
        return {'available': False}
    try:
        return {'available': True, **read_checked(PAIRWISE_REPORT)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '成对排序验证报告校验失败') from exc


@router.get('/cover-rank')
def cover_rank_report():
    if not COVER_REPORT.is_file():
        return {'available': False}
    try:
        return {'available': True, **read_checked(COVER_REPORT)}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '全覆盖最小池排序验证报告校验失败') from exc


@router.get('/rank-coverage/{issue}')
def rank_coverage_issue(issue: str, minimum_target: int = 5, minimum_coverage: float = .5,
                        pool_limit: int = 20, include_observational: bool = True):
    from src.rank_coverage import issue_view
    if not re.fullmatch(r'\d{7}', issue):
        raise HTTPException(404)
    if minimum_target not in (5, 10, 15, 18, 20) or not 0 < minimum_coverage < 1 or not 1 <= pool_limit <= 80:
        raise HTTPException(422, '覆盖目标须为5/10/15/18/20号，参考水平在0与1之间，号码池上限为1～80')
    try:
        return issue_view(DATA_ROOT, issue, minimum_target=minimum_target,
                          minimum_coverage=minimum_coverage, pool_limit=pool_limit,
                          include_observational=include_observational)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(409, '排序覆盖数据或冻结档案校验失败') from exc


@router.get("/issues")
def issues(limit: int = Query(120, ge=1, le=1000)):
    return issue_index(DATA_ROOT, limit)


@router.get('/frozen-pools/{issue}')
def frozen_pools(issue: str):
    from src.recommendations import frozen_pool_catalog
    if not re.fullmatch(r'\d{7}', issue):
        raise HTTPException(404)
    try:
        return frozen_pool_catalog(DATA_ROOT, issue)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(409, '冻结号码池或开奖来源校验失败') from exc


@router.get("/issues/{issue}")
def detail(issue: str, archive: str | None = None, strategy: str | None = None):
    try:
        return issue_detail(DATA_ROOT, issue, archive, strategy)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/files/{artifact:path}")
def artifact(artifact: str):
    if not re.fullmatch(r"(?:daily/\d{7}|interactive/\d{7}/[a-f0-9]{32}|reviews/\d{7}/(?:\d{7}|[a-f0-9]{32})|corrections/\d{7}/(?:\d{7}|[a-f0-9]{32})-v2-(?:nominal|[a-f0-9]{64}))\.json(?:\.tsr)?", artifact):
        raise HTTPException(404)
    root = DATA_ROOT / "recommendations"
    path = root / artifact
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise HTTPException(404)
    return FileResponse(path, filename=path.name)
