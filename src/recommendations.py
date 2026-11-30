"""Operational recommendation archive and draw reviews, separate from confirmation tests.

Only actual issued tickets are archived. Past missing forecasts are never regenerated.
Daily issue/date and the 20:00 operational cutoff are explicitly inferred, not an
official calendar. RFC3161 proves existence; it does not verify that calendar.
"""
import json
import re
from collections import Counter
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from src.fetcher import data_quality, load_from_csv
from src.play_math import PRIZE_TABLE, expand_compound, expand_dantuo
from src.research.audit import (aware_time, digest, environment_snapshot, history_digest,
                                read_checked, registry_lock, source_snapshot, write_new)
from src.research.config import ResearchConfig
from src.research.engine import forecast_next, validate_history
from src.research.pipeline import number_evidence
from src.research.timestamp import stamp_file, verify_timestamp
from src.storage import atomic_write
from src.archive_history import validate_archive_history
from src.prizes import SETTLEMENT_VERSION, award, fixed_table, load_official_prizes, rules_metadata

CHINA = ZoneInfo("Asia/Shanghai")
PRESET_VERSION = 2
DEFAULT_SETTINGS = {"enabled": True, "cutoff_hour": 20, "independent_timestamp": True,
                    "preset_number_mode": "fixed", "efficiency_version": 4, "research": ResearchConfig().to_dict()}
REASONS = {"ticketed": "已进入票组", "not_selected_by_ticket_objective": "进入候选池，但构票目标未选入",
           "replaced_by_rescue": "原融合Top-K号码被救援名额替换", "below_candidate_cutoff": "融合排名未进入候选池",
           "structural_unselected": "确定性分散/组合构票未选入（无专家评分）",
           "historical_evidence_unavailable": "旧记录未保存模型证据，无法追溯筛选原因"}


def utc_now():
    return datetime.now(timezone.utc)


def expanded(plan):
    if plan["mode"] == "compound":
        return expand_compound(plan["pick_n"], plan["compound_numbers"])
    if plan["mode"] == "dantuo":
        return expand_dantuo(plan["pick_n"], plan["bankers"], plan["drags"])
    return plan["tickets"]


def _checked_ticket_sets(tickets):
    if not tickets or any(not 1 <= len(t) <= 10 or len(t) != len(set(t))
                          or any(type(n) is not int or not 1 <= n <= 80 for n in t) for t in tickets):
        raise ValueError("票组号码或注数无效")
    return [set(t) for t in tickets]


def _checked_draw(draw_numbers):
    draw = None if draw_numbers is None else set(draw_numbers)
    if draw is not None and (len(draw) != 20 or any(not 1 <= n <= 80 for n in draw)):
        raise ValueError("复盘须使用20个有效开奖号码")
    return draw


def review_tickets(tickets, draw_numbers=None, evidence=None, *, structural=False, issue=None, official=None):
    """Exposure means number of actual bets containing a number, including duplicates."""
    ticket_sets = _checked_ticket_sets(tickets)
    draw = _checked_draw(draw_numbers)
    exposures = Counter(n for t in tickets for n in t)
    union = set(exposures)
    rows = []
    for n in range(1, 81):
        row = dict(evidence[n - 1]) if evidence else {"number": n}
        row.update(ticket_exposure=exposures[n], draw_hit=None if draw is None else n in draw)
        row.setdefault("reason", "ticketed" if exposures[n] else
                       "structural_unselected" if structural else "historical_evidence_unavailable")
        row["reason_text"] = REASONS[row["reason"]]
        row["recommendation_result"] = ("pending" if draw is None else
            "covered_winner" if n in draw and exposures[n] else
            "uncovered_winner" if n in draw else "recommended_nonwinner" if exposures[n] else "not_selected_nonwinner")
        rows.append(row)
    ticket_rows = []
    for index, (ticket, number_set) in enumerate(zip(tickets, ticket_sets, strict=True), 1):
        winners = None if draw is None else number_set & draw
        hits = None if winners is None else len(winners)
        payment = None if hits is None else award(len(ticket), hits, issue, official)
        fixed = None if payment is None else payment['fixed_prize']
        top = None if hits is None else hits == len(ticket)
        ticket_rows.append({"index": index, "pick_n": len(ticket), "numbers": ticket,
            "hit_numbers": None if winners is None else sorted(winners), "hits": hits,
            "fixed_prize": fixed, "hit_top": top,
            "floating_prize":None if payment is None else payment['floating_prize'],
            "total_prize":None if payment is None else payment['total_prize'],
            "prize_hit_counts": sorted(set(fixed_table(issue)[len(ticket)]) | {len(ticket)}),
            "result": "pending" if hits is None else "floating_top" if payment['is_floating']
                      else "fixed_prize" if fixed > 0 else "no_prize"})
    covered = None if draw is None else sorted(union & draw)
    uncovered = None if draw is None else sorted(draw - union)
    missed_by_reason = None if draw is None else dict(Counter(r["reason"] for r in rows if r["draw_hit"] and not r["ticket_exposure"]))
    total_prize = None if draw is None or any(t['total_prize'] is None for t in ticket_rows) else sum(t['total_prize'] for t in ticket_rows)
    cost=len(tickets)*2.
    summary = {"bets": len(tickets), "cost": cost, "unique_numbers": sorted(union),
        "coverage_count": len(union), "coverage_fraction": len(union) / 80,
        "total_number_positions": sum(exposures.values()), "repeated_number_positions": sum(exposures.values()) - len(union),
        "numbers_repeated": sum(c > 1 for c in exposures.values()), "max_exposure": max(exposures.values()),
        "duplicate_tickets": len(tickets) - len({tuple(sorted(t)) for t in tickets}),
        "exposure_histogram": {str(c): sum(exposures[n] == c for n in range(1, 81)) for c in sorted({0, *exposures.values()})},
        "uniform_expected_covered_winners": len(union) / 4,
        "covered_winners": covered, "uncovered_winners": uncovered,
        "covered_winner_count": None if draw is None else len(covered),
        "draw_recall": None if draw is None else len(covered) / 20,
        "recommended_nonwinners": None if draw is None else sorted(union - draw),
        "missed_winners_by_reason": missed_by_reason,
        "hit_histogram": None if draw is None else dict(Counter(str(t["hits"]) for t in ticket_rows)),
        "max_ticket_hits": None if draw is None else max(t["hits"] for t in ticket_rows),
        "prize_tickets": None if draw is None else sum(t["result"] != "no_prize" for t in ticket_rows),
        "fixed_prize": None if draw is None else sum(t["fixed_prize"] for t in ticket_rows),
        "floating_top_tickets": None if draw is None else sum(t["result"] == "floating_top" for t in ticket_rows),
        "total_prize":total_prize, "prize_complete":None if draw is None else total_prize is not None,
        "net_profit":None if total_prize is None else total_prize-cost,
        "roi":None if total_prize is None else (total_prize-cost)/cost,
        "break_even":None if total_prize is None else total_prize>=cost,
        "profitable":None if total_prize is None else total_prize>cost}
    return {"summary": summary, "numbers": rows, "tickets": ticket_rows,
            "settlement_version":SETTLEMENT_VERSION, "rules":rules_metadata(issue),
            "prize_basis":"official_base_awards" if official else "issue_rules_nominal_base_awards",
            "official_prizes_sha256":official['sha256'] if official else None,
            "explanation_limit": "筛选原因解释算法取舍，不解释随机开奖。中奖不等于回本；基础奖金不含额外派奖，浮动奖无官方奖额时待核实。未获取官方奖额时按该期基础奖表核算，不含限赔调整。"}


def presets(issue, seed, mode, *, version=1):
    # Version 1 remains the fixed recipe used by the existing 61-source study.
    # Daily publication opts into the current version and records that version.
    if type(version) is not int or version not in (1, 2):
        raise ValueError('未知预设方案版本')
    from src.optimizer import generate_optimized_portfolio
    from src.play_plans import NumberMode, generate_compound, generate_dantuo, generate_single_multi
    plans = {}
    names = ("disjoint_5", "disjoint_6", "disjoint_11", "full_coverage_8", "barbell_hedge")
    for name in names + (("compound11_return",) if version == 2 else ()):
        _, tickets, rationale = generate_optimized_portfolio(issue, seed, name, per_issue=mode == "per_issue")
        plans["preset:" + name] = {"tickets": tickets, "rationale": rationale, "number_mode": mode}
    for n, size in ((9, 10), (9, 11), (10, 11)):
        plan = generate_compound(n, issue, size, seed, NumberMode(mode))
        plans["preset:" + plan.strategy_name] = {"tickets": plan.expanded_tickets(), "rationale": plan.rationale, "number_mode": mode}
    for plan in (generate_single_multi(10, issue, 5, seed, NumberMode(mode)),
                 generate_dantuo(7, issue, 2, 12, seed, NumberMode(mode))):
        plans["preset:" + plan.strategy_name] = {"tickets": plan.expanded_tickets(), "rationale": plan.rationale, "number_mode": mode}
    return plans


def archive_root(data):
    root = data / "recommendations"
    root.mkdir(parents=True, exist_ok=True)
    return root


def daily_freeze(data, records, settings, *, clock=utc_now):
    """Strictly next issue, yesterday's complete history, before operational cutoff."""
    validate_history(records)
    now = clock().astimezone(CHINA)
    issue = f"{int(records[-1].issue) + 1:07d}"
    root = archive_root(data)
    path = root / "daily" / f"{issue}.json"
    if path.exists():
        return {"status": "already_frozen", "issue": issue}
    if records[-1].draw_date != now.date() - timedelta(days=1) or issue[:4] != str(now.year):
        return {"status": "waiting_for_history", "message": "只在历史最新日期为昨日且未跨年时推算下一期；休市、缺期或跨年需核对期号"}
    cutoff = datetime.combine(now.date(), time(settings.get("cutoff_hour", 20)), CHINA)
    if now >= cutoff:
        return {"status": "missed_cutoff", "issue": issue, "message": "已过操作截止，禁止事后补发"}
    quality = data_quality(records)
    if quality["missing_issues"]:
        raise ValueError("历史缺期或过期，拒绝自动留档")
    config = ResearchConfig(**settings.get("research", {}))
    forecast = forecast_next(records, issue, config)
    from src.config import get_master_seed
    seed = get_master_seed(data / "config.json")
    plans = presets(issue, seed, settings.get("preset_number_mode", "fixed"), version=PRESET_VERSION)
    efficiency = {}
    if settings.get("efficiency_version", 0) in (1,2,3,4):
        from src.efficiency import efficiency_plans
        efficiency = efficiency_plans(forecast, config.seed,settings['efficiency_version'])
    elif settings.get("efficiency_version", 0) != 0:
        raise ValueError("未知覆盖效率方案版本")
    from src.freeze_policy import primary_recommendation
    primary = primary_recommendation(forecast, efficiency)
    research_comparison = {}
    if settings.get('cutoff_rank_research') is True:
        from src.frozen_number_rank import freeze_comparison
        research_comparison['frozen_number_comparison'] = freeze_comparison(records, forecast, config)
    published = clock().astimezone(CHINA)
    if published < now or published >= cutoff:
        raise ValueError("计算完成已超过操作截止或时钟倒退，拒绝发布")
    # Serialize manual generation and cron, and chain daily archives across releases.
    with registry_lock(root):
        if path.exists():
            return {"status": "already_frozen", "issue": issue}
        prior = sorted((root / "daily").glob("*.json"))
        previous = read_checked(prior[-1])["sha256"] if prior else None
        payload = {"schema_version": 1, "kind": "daily", "issue": issue,
            "published_at": published.isoformat(), "operational_cutoff": cutoff.isoformat(),
            "expected_draw_date": now.date().isoformat(), "schedule_verified": False,
            "schedule_note": "下一期号和日期依昨日缓存推算；20:00是操作截止，不代表官方日程；休市不补造记录",
            "audit_scope": "operational_archive_not_preregistered_confirmation", "previous_sha256": previous,
            "input_history_sha256": history_digest(records), "history_count": len(records),
            "data_cutoff": records[-1].issue, "settings": settings, "preset_master_seed": seed,
            "preset_version": PRESET_VERSION,
            "source": source_snapshot(), "environment": environment_snapshot(), "forecast": forecast, "presets": plans,
            "efficiency": efficiency, "primary_recommendation": primary, **research_comparison}
        envelope = write_new(path, payload)
    return {"status": "frozen", "issue": issue, "sha256": envelope["sha256"], "strategies": len(forecast["variants"]) + len(plans) + len(efficiency)}


def archive_interactive(data, plan, records, *, clock=utc_now):
    if not re.fullmatch(r"\d{7}", plan["issue"]):
        raise ValueError("期号须为7位数字")
    root = archive_root(data)
    tickets = expanded(plan)
    cutoff=plan.get('pool_metadata',{}).get('data_cutoff',records[-1].issue if records else None)
    past = [r for r in records if cutoff and r.issue <= cutoff]
    input_sha = history_digest(past)
    meta = plan.get('pool_metadata', {})
    if (cutoff is not None and (not past or past[-1].issue != cutoff)
            or 'history_sha256' in meta and meta['history_sha256'] != input_sha
            or 'history_count' in meta and meta['history_count'] != len(past)):
        raise ValueError('模型输入前缀与留档历史不一致')
    identity = digest({"issue": plan["issue"], "tickets": tickets, "strategy": plan["strategy_name"],
                       "number_mode": plan["number_mode"], "source": source_snapshot(), "data_cutoff": cutoff})[:32]
    path = root / "interactive" / plan["issue"] / f"{identity}.json"
    with registry_lock(root):
        if not path.exists():
            known = any(r.issue >= plan["issue"] for r in records)
            created = clock().astimezone(CHINA)
            inferred_today = bool(records and not known and int(plan["issue"]) == int(records[-1].issue) + 1
                                  and records[-1].draw_date == created.date() - timedelta(days=1))
            write_new(path, {"schema_version": 1, "kind": "interactive", "issue": plan["issue"],
                "published_at": created.isoformat(), "known_outcome_at_generation": known,
                "operational_cutoff": datetime.combine(created.date(), time(20), CHINA).isoformat() if inferred_today else None,
                "data_cutoff": cutoff, "schedule_verified": False,
                "audit_scope": "interactive_record_not_preregistered_confirmation", "source": source_snapshot(),
                "input_history_sha256": input_sha, "history_count": len(past),
                "cache_data_cutoff": records[-1].issue if records else None,
                "cache_history_count": len(records), "cache_history_sha256": history_digest(records),
                "plan": {**plan, "tickets": tickets}})
    return {"archive_id": identity, "url": f"/reviews?issue={plan['issue']}&archive=interactive:{identity}",
            "known_outcome_at_generation": read_checked(path)["payload"]["known_outcome_at_generation"]}


def paths_for_issue(data, issue):
    root = data / "recommendations"
    daily = root / "daily" / f"{issue}.json"
    return ([daily] if daily.exists() else []) + sorted((root / "interactive" / issue).glob("*.json"))


def daily_plans(payload):
    groups = (payload['forecast']['variants'], payload['presets'], payload.get('efficiency', {}))
    plans = {name: plan for group in groups for name, plan in group.items()}
    if len(plans) != sum(map(len, groups)):
        raise ValueError('冻结策略名称重复')
    return plans


def frozen_pool_catalog(data, issue):
    """Serve actual archived pools without building the diagnostic review."""
    if not re.fullmatch(r'\d{7}', issue):
        raise ValueError('期号须为7位数字')
    path = data / 'recommendations' / 'daily' / f'{issue}.json'
    if not path.is_file():
        return {'issue': issue, 'missing': True}
    envelope = read_checked(path)
    payload = envelope['payload']
    if payload['kind'] != 'daily' or payload['issue'] != issue or payload['data_cutoff'] >= issue:
        raise ValueError('每日档案期号、类型或数据截止不匹配')
    records = load_from_csv(data / 'kl8_history.csv')
    validate_archive_history(payload, records)
    draw = next((r for r in records if r.issue == issue), None)
    numbers = draw.sorted_numbers() if draw else None
    winning_numbers = _checked_draw(numbers)
    official = load_official_prizes(data, issue, draw)

    from src.freeze_policy import checked_primary
    from src.research.timestamp import publication_evidence
    primary = checked_primary(payload)
    proof = publication_evidence(path, payload['published_at'], payload.get('operational_cutoff'))
    rows = []
    for name, plan in daily_plans(payload).items():
        tickets = _checked_ticket_sets(plan['tickets'])
        union = set().union(*tickets)
        cost = 2. * len(tickets)
        hits = total = None
        if winning_numbers is not None:
            hits = len(union & winning_numbers)
            payments = [award(len(t), len(t & winning_numbers), issue, official)['total_prize'] for t in tickets]
            if all(payment is not None for payment in payments):
                total = sum(payments)
        rows.append({'name': name, 'unique_numbers': sorted(union), 'bets': len(tickets), 'cost': cost,
                     'covered_winner_count': hits, 'total_prize': total,
                     'net_profit': None if total is None else total - cost})
    return {'issue': issue, 'archive_id': 'daily', 'draw_numbers': numbers, 'strategies': rows,
            'primary_recommendation': {'strategy': primary['strategy']} if primary else None,
            'provenance': {'sha256': envelope['sha256'],
                           'publication_order_verified': proof['publication_order_verified']}}


def archive_review(payload, draw, archive_sha, official=None):
    if payload["kind"] == "daily":
        forecast = payload["forecast"]
        strategies = {name: review_tickets(p["tickets"], draw.numbers if draw else None,
                        number_evidence(forecast, name, draw.numbers if draw else None), issue=payload['issue'], official=official)
                      for name, p in forecast["variants"].items()}
        for name, plan in forecast["variants"].items():
            from src.research.scoring import EXPERTS
            strategies[name]["expert_weights"] = dict(zip(EXPERTS, plan["weights"]))
            strategies[name]["pipeline"] = {key: plan[key] for key in
                ("weights", "evidence_weight", "fusion_top_k", "core", "rescue", "rescue_sources",
                 "candidate_pool", "not_ticketed", "removed_from_fusion", "evidence_retention")}
            stages = {"expert_top_k_union": sorted({n for ns in forecast["expert_top_k"].values() for n in ns}),
                      **{key: plan[key] for key in ("fusion_top_k", "core", "rescue", "candidate_pool", "final_union")}}
            strategies[name]["funnel"] = [{"stage": stage, "size": len(numbers), "numbers": numbers,
                "draw_hits": None if draw is None else len(set(numbers) & draw.numbers),
                "hit_numbers": None if draw is None else sorted(set(numbers) & draw.numbers)}
                for stage, numbers in stages.items()]
            strategies[name]["expert_top_k"] = forecast["expert_top_k"]
        for name, plan in payload["presets"].items():
            strategies[name] = review_tickets(plan["tickets"], draw.numbers if draw else None, structural=True, issue=payload['issue'], official=official)
            strategies[name].update(rationale=plan["rationale"], number_mode=plan["number_mode"])
        for name, plan in payload.get("efficiency", {}).items():
            evidence = None
            if plan.get('parent_strategy'):
                evidence = number_evidence(forecast, plan['parent_strategy'], draw.numbers if draw else None)
                selected = {n for ticket in plan['tickets'] for n in ticket}
                for row in evidence:
                    row.update(reason='ticketed' if row['number'] in selected else 'below_candidate_cutoff',
                               in_candidate_pool=row['number'] in selected, in_core=row['number'] in selected,
                               rescued=False)
            strategies[name] = review_tickets(plan['tickets'], draw.numbers if draw else None, evidence, structural=evidence is None, issue=payload['issue'], official=official)
            strategies[name].update(rationale=plan['rationale'], number_mode=plan['number_mode'],
                                    efficiency_version=plan['version'], objective=plan['objective'])
    else:
        plan = payload["plan"]
        strategies = {plan["strategy_name"]: review_tickets(plan["tickets"], draw.numbers if draw else None, plan.get('pool_evidence'),structural=not plan.get('pool_evidence'), issue=payload['issue'], official=official)}
        strategies[plan["strategy_name"]].update(rationale=plan.get("rationale"), number_mode=plan.get("number_mode"))
        if plan.get('pool_metadata'):
            strategies[plan['strategy_name']]['pool_metadata']=plan['pool_metadata']
    return {"schema_version": 1, "settlement_version":SETTLEMENT_VERSION,
        "official_prizes_sha256":official['sha256'] if official else None,
        "archive_sha256": archive_sha, "issue": payload["issue"],
        "draw_date": draw.draw_date.isoformat() if draw else None,
        "draw_numbers": draw.sorted_numbers() if draw else None, "strategies": strategies}


def settle_archives(data, records, *, clock=utc_now):
    root = archive_root(data)
    by_issue = {r.issue: r for r in records}
    count = 0
    prefixes = {}
    with registry_lock(root):
        for path in sorted(root.glob("daily/*.json")) + sorted(root.glob("interactive/*/*.json")):
            envelope = read_checked(path)
            payload = envelope["payload"]
            draw = by_issue.get(payload["issue"])
            if draw is None:
                continue
            history_validation = validate_archive_history(payload, records, prefixes=prefixes)
            target = root / "reviews" / payload["issue"] / (path.stem + ".json")
            official=load_official_prizes(data,payload['issue'],draw)
            prior_sha=None
            if target.exists():
                prior=read_checked(target);old = prior['payload']
                if old["archive_sha256"] != envelope["sha256"] or old["draw_numbers"] != draw.sorted_numbers() or old["draw_date"] != draw.draw_date.isoformat():
                    raise ValueError("复盘后的原始推荐或开奖结果已变化，拒绝覆盖")
                if old.get('settlement_version')==SETTLEMENT_VERSION and old.get('official_prizes_sha256')==(official['sha256'] if official else None):
                    continue
                prior_sha=prior['sha256']
                target=correction_path(data,payload['issue'],path.stem,official)
                if target.exists():
                    checked=read_checked(target)['payload']
                    if checked['archive_sha256']!=envelope['sha256'] or checked['draw_numbers']!=draw.sorted_numbers() or checked['draw_date']!=draw.draw_date.isoformat() or checked['supersedes_review_sha256']!=prior_sha:
                        raise ValueError('核算更正与原推荐或开奖不一致')
                    continue
            result = archive_review(payload, draw, envelope["sha256"], official)
            result.update(reviewed_at=clock().isoformat(), outcome_sha256=history_digest([draw]))
            if history_validation:
                result['history_validation'] = history_validation
            if prior_sha:
                result.update(supersedes_review_sha256=prior_sha,correction_reason='按期号奖表及官方基础奖额修正；原推荐和原复盘保留')
            write_new(target, result)
            count += 1
    return count


def correction_path(data, issue, identity, official):
    tag=official['sha256'] if official else 'nominal'
    return data/'recommendations/corrections'/issue/f'{identity}-v2-{tag}.json'


def timestamp_pending(data, records, *, clock=utc_now):
    """Retry unsealed publications only while still conservatively before cutoff."""
    root = archive_root(data)
    known = {r.issue for r in records}
    stamped, failed = [], []
    now = clock().astimezone(CHINA)
    paths = sorted(root.glob("daily/*.json")) + sorted(root.glob("interactive/*/*.json"))
    for path in paths:
        p = read_checked(path)["payload"]
        if path.with_suffix(".json.tsr").exists() or p.get("known_outcome_at_generation"):
            continue
        if not p.get("operational_cutoff"):
            continue
        cutoff = aware_time(p["operational_cutoff"])
        if now >= cutoff or p["issue"] in known:
            failed.append({"issue": p["issue"], "error": "已过操作截止或已获开奖，缺少独立时间戳，禁止补签为开奖前证据"})
            continue
        try:
            stamp = stamp_file(path)
            if aware_time(stamp["signed_at"]) >= cutoff:
                raise ValueError("独立签署晚于操作截止，不能作为及时冻结证据")
            stamped.append(p["issue"])
        except (ValueError, OSError, RuntimeError) as exc:
            failed.append({"issue": p["issue"], "error": str(exc)[:200]})
        except Exception as exc:  # requests failures must not undo an immutable archive.
            failed.append({"issue": p["issue"], "error": str(exc)[:200]})
        if len(stamped) + len(failed) >= 5:
            break
    return {"stamped": stamped, "failed": failed}


def recommendation_tick(data, *, clock=utc_now):
    settings_path = data / "recommendations.json"
    if not settings_path.exists():
        return {"status": "unconfigured"}
    settings = json.loads(settings_path.read_text())
    records = load_from_csv(data / "kl8_history.csv")
    review_error = None
    try:
        settled = settle_archives(data, records, clock=clock)
    except (ValueError, KeyError, OSError) as exc:
        # A failed old review must not prevent today's independently validated
        # publication. The failure remains visible and is never counted as zero.
        settled = None
        review_error = str(exc)[:1000]
    frozen = daily_freeze(data, records, settings, clock=clock) if settings.get("enabled") else {"status": "disabled"}
    stamps = timestamp_pending(data, records, clock=clock) if settings.get("independent_timestamp") else {"stamped": [], "failed": []}
    result = {**frozen, "settled_archives": settled, "timestamps": stamps, "checked": clock().isoformat()}
    if review_error:
        result['review_error'] = review_error
    atomic_write(data / "recommendation-status.json", json.dumps(result, ensure_ascii=False))
    return result


def saved_provenance(plan, draw):
    try:
        created = aware_time(plan["created_at"]).astimezone(CHINA)
    except (ValueError, TypeError):
        return "unknown_local_time"
    if draw and created.date() > draw.draw_date:
        return "saved_after_draw_date"
    if draw and created.date() == draw.draw_date and created.hour >= 20:
        return "saved_after_operational_cutoff"
    return "local_time_only_not_independently_verified"


def issue_index(data, limit=120):
    from src.play_store import load_play
    draws = load_from_csv(data / "kl8_history.csv")
    saved = load_play(data / "play_predictions.json")
    issues = {p.issue for p in saved}
    root = data / "recommendations"
    issues.update(p.stem for p in (root / "daily").glob("*.json"))
    issues.update(p.name for p in (root / "interactive").glob("*") if p.is_dir())
    # Show recent missing periods instead of implying there are archives for every draw.
    issues.update(r.issue for r in draws[-limit:])
    draw_map = {r.issue: r for r in draws}
    rows = []
    for issue in sorted(issues, reverse=True)[:limit]:
        paths = paths_for_issue(data, issue)
        rows.append({"issue": issue, "draw_date": draw_map[issue].draw_date.isoformat() if issue in draw_map else None,
                     "status": "settled" if issue in draw_map else "pending", "archives": len(paths),
                     "saved_plans": sum(p.issue == issue for p in saved),
                     "missing_auto_archive": not any(p.parent.name == "daily" for p in paths)})
    config = data / "recommendations.json"
    status = data / "recommendation-status.json"
    return {"issues": rows, "enabled": json.loads(config.read_text()).get("enabled", False) if config.exists() else False,
            "automation": json.loads(status.read_text()) if status.exists() else {"status": "unconfigured"},
            "reason_labels": REASONS, "confirmation_window_configured": (data / "automation.json").exists()}


def issue_detail(data, issue, archive_id=None, strategy=None):
    from src.play_store import load_play
    if not re.fullmatch(r"\d{7}", issue):
        raise ValueError("期号须为7位数字")
    records = load_from_csv(data / "kl8_history.csv")
    draw = next((r for r in records if r.issue == issue), None)
    official=load_official_prizes(data,issue,draw)
    correction=None
    sources = []
    for path in paths_for_issue(data, issue):
        envelope = read_checked(path)
        p = envelope["payload"]
        key = "daily" if p["kind"] == "daily" else "interactive:" + path.stem
        sources.append((key, path, envelope))
    saved = [p for p in load_play(data / "play_predictions.json") if p.issue == issue]
    sources.extend(("saved:" + p.id, None, p.to_dict()) for p in saved)
    response = {"issue": issue, "draw_numbers": draw.sorted_numbers() if draw else None,
                "draw_date": draw.draw_date.isoformat() if draw else None,
                "sources": [{"id": k, "kind": "saved" if path is None else e["payload"]["kind"],
                             "created_at": e["created_at"] if path is None else e["payload"]["published_at"]} for k, path, e in sources]}
    if not sources:
        return {**response, "missing": True, "message": "本期没有保存的实际推荐，禁止事后补造推荐数据。历史OOS请到研究页查看。"}
    source = next((row for row in sources if row[0] == archive_id), None) if archive_id else sources[0]
    if source is None:
        raise KeyError("本期不存在该档案")
    key, path, envelope = source
    if path is None:
        result = {"strategies": {envelope["strategy_name"]: review_tickets(expanded(envelope), draw.numbers if draw else None, issue=issue, official=official)}}
        provenance = {"kind": "saved", "timing": saved_provenance(envelope, draw), "independent_timestamp_verified": False,
                      "evidence_available": False, "created_at": envelope["created_at"]}
    else:
        p = envelope["payload"]
        history_validation = validate_archive_history(p, records)
        review_path = data / "recommendations/reviews" / issue / (path.stem + ".json")
        result = read_checked(review_path)["payload"] if review_path.exists() else archive_review(p, draw, envelope["sha256"], official)
        if result["archive_sha256"] != envelope["sha256"] or (draw and (result["draw_numbers"] != draw.sorted_numbers() or result["draw_date"] != draw.draw_date.isoformat())):
            raise ValueError("原始推荐或开奖与已冻结复盘不一致")
        if review_path.exists() and (result.get('settlement_version')!=SETTLEMENT_VERSION or result.get('official_prizes_sha256')!=(official['sha256'] if official else None)):
            prior=read_checked(review_path)
            corrected=correction_path(data,issue,path.stem,official)
            result=read_checked(corrected)['payload'] if corrected.exists() else archive_review(p,draw,envelope['sha256'],official)
            if result['archive_sha256']!=envelope['sha256'] or result['draw_numbers']!=draw.sorted_numbers() or result['draw_date']!=draw.draw_date.isoformat() or (corrected.exists() and result['supersedes_review_sha256']!=prior['sha256']):
                raise ValueError('核算更正与原推荐或开奖不一致')
            correction={'applied':True,'persisted':corrected.exists(), 'original_review_sha256':prior['sha256'],
                        'file':str(corrected.relative_to(data/'recommendations')) if corrected.exists() else None,
                        'reason':'按期号及官方基础奖额核算，原推荐和原复盘均保留'}
        from src.research.timestamp import publication_evidence
        proof = publication_evidence(path, p['published_at'], p.get('operational_cutoff'))
        stamp = proof['timestamp']
        provenance = {"kind": p["kind"], "sha256": envelope["sha256"], "published_at": p["published_at"],
                      "data_cutoff": p["data_cutoff"], "operational_cutoff": p.get("operational_cutoff"),
                      "schedule_verified": False, "audit_scope": p["audit_scope"], "timestamp": stamp,
                      "independent_timestamp_verified": stamp is not None, **proof,
                      "known_outcome_at_generation": p.get("known_outcome_at_generation", False),
                      "review_persisted": review_path.exists(), "evidence_available": p["kind"] == "daily"}
        if history_validation:
            provenance['history_validation'] = history_validation
    from src.freeze_policy import checked_primary
    primary = checked_primary(envelope['payload']) if path is not None else None
    names = list(result["strategies"])
    selected = strategy or (primary['strategy'] if primary else 'efficiency:model:4' if 'efficiency:model:4' in names else "fusion_adaptive" if "fusion_adaptive" in names else names[0])
    if selected not in names:
        raise KeyError("策略不存在")
    from src.efficiency import compact_preview
    preview = compact_preview([t['numbers'] for t in result['strategies'][selected]['tickets']], draw.numbers if draw else None, issue=issue, official=official)
    from src.concentration import dispersion_review, exact_portfolio
    selected_tickets = result['strategies'][selected]['tickets']
    dispersion = dispersion_review(selected_tickets, draw.numbers if draw else None)
    structure = exact_portfolio([t['numbers'] for t in selected_tickets], issue=issue)
    from src.pool_cover import review_pool
    pool_ranking=None
    if path is not None:
        payload=envelope['payload']
        plan=payload.get('efficiency',{}).get(selected,{}) if payload['kind']=='daily' else payload.get('plan',{})
        if payload['kind']=='daily' and not plan:
            plan=payload['forecast']['variants'].get(selected,{})
        pool_ranking=plan.get('ranking') or plan.get('pool_metadata',{}).get('ranking')
    pool_review=review_pool(result['strategies'][selected]['summary']['unique_numbers'],
                           draw.numbers if draw else None,pool_ranking)
    from src.number_explanations import explain_numbers
    explanation=explain_numbers(envelope['payload'] if path is not None else None,selected,selected_tickets,
                                draw.numbers if draw else None)
    from src.primary_review import primary_review
    primary_diagnostic = None
    if primary:
        primary_detail = result['strategies'][primary['strategy']]
        primary_explanation = explanation if selected == primary['strategy'] else explain_numbers(
            envelope['payload'], primary['strategy'], primary_detail['tickets'], draw.numbers if draw else None)
        primary_diagnostic = primary_review(primary, primary_detail, primary_explanation, draw.numbers if draw else None)
    from src.rank_focus import rank_diagnostics
    rank_quality=({**rank_diagnostics(explanation['ranking'],draw.numbers if draw else None),
                   'model':explanation['model'],'reference_only':explanation['reference_only']}
                  if explanation['available'] else {'available':False,'reason':'原档案未保存完整排名，不能事后恢复'})
    cross_pool=None
    if path is not None and envelope['payload'].get('kind')=='daily':
        from src.cross_pool import actual_pool_review
        frozen=envelope['payload']
        cross_pool=actual_pool_review(result['strategies'],frozen['forecast']['variants']['fusion_adaptive']['fusion_ranking'],
            frozen.get('settings',{}).get('research',{}).get('seed',ResearchConfig.seed),issue,draw.numbers if draw else None)
    detail=dict(result['strategies'][selected])
    derived={r['number']:r for r in explanation['ranked_numbers']}
    detail['numbers']=[{**row,**derived[row['number']], 'archived_reason_text':row['reason_text'],
                        'reason_text':derived[row['number']]['selection_reason']} for row in detail['numbers']]
    from src.coverage_budget import compare_coverage,issued_coverage_options
    from src.budget_review import issued_budget_curve
    coverage_options=issued_coverage_options(result['strategies'],draw.numbers if draw else None)
    budget_curve=issued_budget_curve(result['strategies'],draw.numbers if draw else None) if key=='daily' else None
    coverage_comparison=None
    if 'fusion_adaptive' in result['strategies']:
        baseline=[t['numbers'] for t in result['strategies']['fusion_adaptive']['tickets']]
        coverage_comparison={**compare_coverage(baseline,[t['numbers'] for t in selected_tickets],draw.numbers if draw else None),
                             'basis':'same_frozen_archive_actual_fusion_baseline'}
    elif path is not None:
        baseline=envelope['payload'].get('plan',{}).get('pool_metadata',{}).get('baseline_tickets')
        if baseline:
            coverage_comparison={**compare_coverage(baseline,[t['numbers'] for t in selected_tickets],draw.numbers if draw else None),
                                 'basis':'same_generation_history_only_baseline'}
    frozen_comparison = {}
    if key == 'daily':
        from src.frozen_number_rank import comparison_view
        comparison = comparison_view(envelope['payload'], response['draw_numbers'])
        if comparison is not None:
            frozen_comparison['frozen_number_comparison'] = comparison
    return {**response, "archive_id": key, "provenance": provenance, "compact_preview": preview,
            "correction":correction, "dispersion":dispersion, "structure":structure,"pool_review":pool_review,
            "strategies": [{"name": name, **value["summary"]} for name, value in result["strategies"].items()],
            "strategy": selected, "detail": detail,"number_explanation":explanation,
            "coverage_options":coverage_options,"coverage_comparison":coverage_comparison,"rank_quality":rank_quality,
            "cross_pool":cross_pool,"budget_curve":budget_curve,"primary_recommendation":primary,
            "primary_review":primary_diagnostic, **frozen_comparison}
