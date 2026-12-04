//! Rust resident service. Read paths never load Python/BLAS; compatibility
//! requests and research jobs run in bounded, disposable child processes.
use axum::{
    body::{to_bytes, Body},
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use base64::{
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
    Engine,
};
use chrono::{Datelike, Local, NaiveDate, Utc};
use rand::RngCore;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs, io,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex, Semaphore},
};
use tokio_util::io::ReaderStream;

type ApiResult<T> = Result<T, (StatusCode, String)>;
const COMPUTE_BUSY: &str = "计算任务正在运行，请稍后重试";
const INTERACTIVE_WAIT: Duration = Duration::from_secs(20);
const INTERACTIVE_QUEUE: usize = 4;

#[derive(Clone)]
struct App {
    python: String,
    compute: Arc<Semaphore>,
    interactive_queue: Arc<Semaphore>,
    native: Arc<Semaphore>,
    compatibility: Arc<Mutex<Option<Worker>>>,
}
struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    last_used: std::time::Instant,
}
fn err(code: u16, message: impl ToString) -> (StatusCode, String) {
    (StatusCode::from_u16(code).unwrap(), message.to_string())
}
fn internal(e: impl ToString) -> (StatusCode, String) {
    eprintln!("request failed: {}", e.to_string());
    err(503, "存储或任务暂时不可用")
}
fn now() -> f64 {
    Utc::now().timestamp_millis() as f64 / 1000.
}
fn env_flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}
fn auth_path() -> PathBuf {
    std::env::var_os("LOTTERY_AUTH_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/auth.json"))
}
fn write_private(path: &Path, contents: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let temporary = path.with_extension("tmp");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temporary)?;
    io::Write::write_all(&mut file, contents)?;
    file.sync_all()?;
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
    fs::rename(&temporary, path)
}
/// Creates the administrator account once; the password is only written to a mode-600 file.
fn initialize_admin() -> io::Result<()> {
    let path = auth_path();
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut secret = [0u8; 24];
    let mut salt = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut secret);
    rand::thread_rng().fill_bytes(&mut salt);
    let password = URL_SAFE_NO_PAD.encode(secret);
    let mut hash = [0u8; 32];
    pbkdf2::pbkdf2_hmac::<Sha256>(password.as_bytes(), &salt, 600_000, &mut hash);
    let config =
        json!({"username":"admin","salt":hex::encode(salt),"password_hash":hex::encode(hash)});
    write_private(&path, config.to_string().as_bytes())?;
    let credentials = path.with_file_name("admin-password.txt");
    write_private(&credentials, format!("{password}\n").as_bytes())?;
    println!(
        "Administrator initialized; credentials are in {} (mode 600).",
        credentials.display()
    );
    Ok(())
}
fn read_json(path: impl AsRef<Path>) -> ApiResult<Value> {
    serde_json::from_slice(&fs::read(path).map_err(internal)?).map_err(internal)
}
fn optional_json(path: impl AsRef<Path>) -> ApiResult<Value> {
    if path.as_ref().is_file() {
        read_json(path)
    } else {
        Ok(Value::Null)
    }
}
fn db(path: impl AsRef<Path>, writable: bool) -> ApiResult<Connection> {
    let conn = if writable {
        Connection::open(path)
    } else {
        Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
    }
    .map_err(internal)?;
    conn.busy_timeout(Duration::from_secs(30))
        .map_err(internal)?;
    if writable {
        conn.pragma_update(None, "synchronous", "FULL")
            .map_err(internal)?;
    }
    Ok(conn)
}
fn auth_db() -> ApiResult<Connection> {
    db(auth_path().with_extension("sqlite3"), true)
}
fn token(headers: &HeaderMap) -> String {
    headers
        .get("cookie")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .split(';')
        .find_map(|c| c.trim().strip_prefix("lottery_session="))
        .unwrap_or("")
        .to_owned()
}
fn active(headers: &HeaderMap) -> ApiResult<Option<String>> {
    let token = token(headers);
    if token.is_empty() {
        return Ok(None);
    }
    auth_db()?
        .query_row(
            "SELECT csrf FROM sessions WHERE token=?1 AND expires>?2",
            params![hex::encode(Sha256::digest(token.as_bytes())), now()],
            |r| r.get(0),
        )
        .optional()
        .map_err(internal)
}
fn limit(headers: &HeaderMap, ip: &str, bucket: &str, max: i64, seconds: f64) -> ApiResult<()> {
    let ip = if env_flag("LOTTERY_TRUST_PROXY") {
        headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .unwrap_or(ip)
    } else {
        ip
    };
    let mut conn = auth_db()?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(internal)?;
    let key = format!("{bucket}:{ip}");
    let time = now();
    let row: Option<(f64, i64)> = tx
        .query_row(
            "SELECT started,count FROM limits WHERE key=?1",
            [&key],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .map_err(internal)?;
    let (started, count) = match row {
        Some((start, count)) if time - start < seconds => (start, count + 1),
        _ => (time, 1),
    };
    tx.execute(
        "INSERT OR REPLACE INTO limits VALUES (?1,?2,?3)",
        params![key, started, count],
    )
    .map_err(internal)?;
    tx.execute("DELETE FROM limits WHERE started<?1", [time - 86400.])
        .map_err(internal)?;
    tx.commit().map_err(internal)?;
    if count > max {
        return Err(err(429, "请求过于频繁，请稍后再试"));
    }
    Ok(())
}
fn protect(method: &str, path: &str, headers: &HeaderMap, ip: &str) -> ApiResult<()> {
    if !matches!(method, "POST" | "PUT" | "PATCH" | "DELETE") || !path.starts_with("/api/") {
        return Ok(());
    }
    if let Some(origin) = headers.get("origin") {
        let origin = origin.to_str().map_err(|_| err(403, "跨站写入被拒绝"))?;
        let authority = origin
            .split_once("://")
            .map(|(_, s)| s.split('/').next().unwrap_or(""))
            .unwrap_or("");
        if authority
            != headers
                .get("host")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
        {
            return Err(err(403, "跨站写入被拒绝"));
        }
    }
    if env_flag("LOTTERY_REQUIRE_HTTPS")
        && headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            != Some("https")
    {
        return Err(err(403, "请通过HTTPS登录和操作"));
    }
    if path != "/api/auth/login" {
        let csrf = active(headers)?.ok_or_else(|| err(401, "请先登录管理员"))?;
        let provided = headers
            .get("x-csrf-token")
            .map(|v| v.as_bytes())
            .unwrap_or(b"");
        if !bool::from(csrf.as_bytes().ct_eq(provided)) {
            return Err(err(403, "登录状态校验失败，请刷新页面"));
        }
        limit(headers, ip, "write", 60, 60.)?;
    }
    Ok(())
}
fn login(headers: &HeaderMap, ip: &str, body: &[u8]) -> ApiResult<Response> {
    let input: Value = serde_json::from_slice(body).map_err(|_| err(422, "无效登录参数"))?;
    let username = input["username"]
        .as_str()
        .filter(|s| s.chars().count() <= 128)
        .ok_or_else(|| err(422, "无效用户名"))?;
    let password = input["password"]
        .as_str()
        .filter(|s| s.chars().count() <= 256)
        .ok_or_else(|| err(422, "无效密码"))?;
    limit(headers, ip, "login", 5, 300.)?;
    let config = read_json(auth_path())?;
    let salt = hex::decode(
        config["salt"]
            .as_str()
            .ok_or_else(|| err(503, "无效账号配置"))?,
    )
    .map_err(internal)?;
    let expected = hex::decode(config["password_hash"].as_str().unwrap_or("")).map_err(internal)?;
    let mut hash = [0u8; 32];
    pbkdf2::pbkdf2_hmac::<Sha256>(password.as_bytes(), &salt, 600_000, &mut hash);
    if !bool::from(hash.as_slice().ct_eq(&expected))
        || !bool::from(
            username
                .as_bytes()
                .ct_eq(config["username"].as_str().unwrap_or("").as_bytes()),
        )
    {
        return Err(err(401, "用户名或密码错误"));
    }
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    let token = URL_SAFE_NO_PAD.encode(bytes);
    let mut csrf = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut csrf);
    let csrf = URL_SAFE_NO_PAD.encode(csrf);
    let conn = auth_db()?;
    conn.execute("DELETE FROM sessions WHERE expires<?1", [now()])
        .map_err(internal)?;
    conn.execute(
        "INSERT INTO sessions VALUES (?1,?2,?3)",
        params![
            hex::encode(Sha256::digest(token.as_bytes())),
            csrf,
            now() + 43200.
        ],
    )
    .map_err(internal)?;
    let mut response =
        Json(json!({"authenticated":true,"csrf_token":csrf,"username":username})).into_response();
    let secure = if env_flag("LOTTERY_REQUIRE_HTTPS") {
        "; Secure"
    } else {
        ""
    };
    response.headers_mut().insert(
        "set-cookie",
        HeaderValue::from_str(&format!(
            "lottery_session={token}; Path=/; Max-Age=43200; HttpOnly; SameSite=Strict{secure}"
        ))
        .unwrap(),
    );
    Ok(response)
}
#[derive(serde::Deserialize)]
struct CsvDraw {
    issue: String,
    date: NaiveDate,
    numbers: String,
}
#[derive(Clone)]
struct Draw {
    issue: String,
    date: NaiveDate,
    numbers: Vec<u8>,
}
impl Draw {
    fn json(&self) -> Value {
        json!({"issue":self.issue,"date":self.date,"numbers":self.numbers})
    }
}
fn draws() -> ApiResult<Vec<Draw>> {
    let path = Path::new("data/kl8_history.csv");
    if !path.exists() {
        return Ok(vec![]);
    }
    let mut reader = csv::Reader::from_path(path).map_err(internal)?;
    let mut out = Vec::new();
    for row in reader.deserialize::<CsvDraw>() {
        let row = row.map_err(internal)?;
        let mut nums: Vec<u8> = row
            .numbers
            .split(',')
            .map(|s| s.parse::<u8>())
            .collect::<Result<_, _>>()
            .map_err(internal)?;
        nums.sort_unstable();
        nums.dedup();
        if nums.len() != 20
            || nums[0] < 1
            || nums[19] > 80
            || row.issue.len() != 7
            || !row.issue.bytes().all(|c| c.is_ascii_digit())
        {
            return Err(err(503, "无效开奖记录"));
        }
        out.push(Draw {
            issue: row.issue,
            date: row.date,
            numbers: nums,
        });
    }
    out.sort_by(|a, b| a.issue.cmp(&b.issue));
    if out
        .windows(2)
        .any(|w| w[0].issue == w[1].issue || w[0].date > w[1].date)
    {
        return Err(err(503, "开奖历史顺序异常"));
    }
    Ok(out)
}
fn quality(draws: &[Draw]) -> Value {
    let mut years: BTreeMap<&str, HashSet<usize>> = BTreeMap::new();
    for row in draws {
        years
            .entry(&row.issue[..4])
            .or_default()
            .insert(row.issue[4..].parse().unwrap());
    }
    let mut missing = Vec::new();
    for (year, indices) in years {
        for i in *indices.iter().min().unwrap()..*indices.iter().max().unwrap() {
            if !indices.contains(&i) {
                missing.push(format!("{year}{i:03}"));
            }
        }
    }
    let latest = draws.last();
    let age = latest.map(|r| (Local::now().date_naive() - r.date).num_days());
    json!({"latest_date":latest.map(|r|r.date),"age_days":age,"stale":age.is_none_or(|a|a>2),"complete_within_cached_range":missing.is_empty(),"missing_issues":missing,"next_issue_verified":false,"next_issue_note":"下一期为推算值；保存或冻结前请核对官方期号与开奖日期"})
}
fn plays() -> ApiResult<Vec<Value>> {
    let path = Path::new("data/play_predictions.sqlite3");
    if !path.exists() {
        return if Path::new("data/play_predictions.json").exists() {
            serde_json::from_value(read_json("data/play_predictions.json")?).map_err(internal)
        } else {
            Ok(vec![])
        };
    }
    let conn = db(path, false)?;
    let mut stmt = conn
        .prepare("SELECT payload FROM plays ORDER BY rowid")
        .map_err(internal)?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(internal)?;
    rows.map(|s| serde_json::from_str(&s.map_err(internal)?).map_err(internal))
        .collect()
}
fn num(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(0.)
}
fn summary(plays: &[Value]) -> Value {
    let settled: Vec<_> = plays.iter().filter(|r| r["status"] != "pending").collect();
    let winners: Vec<_> = settled
        .iter()
        .copied()
        .filter(|r| r["hit_top"] == true || num(r, "prize_fixed") > 0.)
        .collect();
    let tops: Vec<_> = settled
        .iter()
        .copied()
        .filter(|r| r["hit_top"] == true)
        .collect();
    let issues = |rs: &Vec<&Value>| {
        rs.iter()
            .filter_map(|r| r["issue"].as_str())
            .collect::<HashSet<_>>()
            .len()
    };
    let cost: f64 = plays.iter().map(|r| num(r, "cost")).sum();
    let settled_cost: f64 = settled.iter().map(|r| num(r, "cost")).sum();
    let prize: f64 = settled.iter().map(|r| num(r, "prize_fixed")).sum();
    let incomplete = settled
        .iter()
        .filter(|r| r["prize_complete"] != true)
        .count();
    let base =
        (incomplete == 0).then(|| settled.iter().map(|r| num(r, "prize_total")).sum::<f64>());
    json!({"total":plays.len(),"pending":plays.len()-settled.len(),"settled":settled.len(),"top_periods":issues(&tops),"any_prize_periods":issues(&winners),"win_rate":if settled.is_empty(){0.}else{winners.len() as f64/settled.len() as f64},"total_cost":cost,"total_fixed_prize":prize,"net_profit":prize-settled_cost,"total_base_prize":base,"net_base":base.map(|p|p-settled_cost),"incomplete_prize_plans":incomplete,"pending_cost":plays.iter().filter(|r|r["status"]=="pending").map(|r|num(r,"cost")).sum::<f64>(),"settled_cost":settled_cost,"winning_plans":winners.len(),"top_plans":tops.len(),"settled_issues":issues(&settled),"max_hits_best":settled.iter().map(|r|num(r,"max_hits") as i64).max()})
}
fn jobs(id: Option<&str>) -> ApiResult<Value> {
    let path = Path::new("data/research_runs/jobs.sqlite3");
    if !path.exists() {
        return if id.is_some() {
            Err(err(404, "任务不存在"))
        } else {
            Ok(json!([]))
        };
    }
    let conn = db(path, false)?;
    let mut stmt=conn.prepare("SELECT id,kind,status,done,total,cancel,created,updated,error FROM jobs WHERE (?1 IS NULL OR id=?1) ORDER BY created DESC LIMIT 100").map_err(internal)?;
    let rows=stmt.query_map([id],|r|Ok(json!({"id":r.get::<_,String>(0)?,"kind":r.get::<_,String>(1)?,"status":r.get::<_,String>(2)?,"done":r.get::<_,i64>(3)?,"total":r.get::<_,i64>(4)?,"cancel":r.get::<_,i64>(5)?,"created":r.get::<_,f64>(6)?,"updated":r.get::<_,f64>(7)?,"error":r.get::<_,Option<String>>(8)?}))).map_err(internal)?;
    let mut rows: Vec<Value> = rows.collect::<Result<_, _>>().map_err(internal)?;
    if let Some(id) = id {
        let mut job = rows.pop().ok_or_else(|| err(404, "任务不存在"))?;
        if job["status"] == "completed" {
            job["report_url"] = json!(format!("/api/research/runs/{id}/report.json"));
            job["trace_url"] = json!(format!("/api/research/runs/{id}/trace.jsonl.gz"));
        }
        Ok(job)
    } else {
        Ok(json!(rows))
    }
}
fn valid_uuid(id: &str) -> ApiResult<String> {
    uuid::Uuid::parse_str(id)
        .map(|id| id.to_string())
        .map_err(|_| err(422, "无效任务ID"))
}
fn optimization_cache() -> ApiResult<Option<Value>> {
    let path = Path::new("data/runtime-cache/optimization.json");
    if !path.exists() {
        return Ok(None);
    }
    let cached = read_json(path)?;
    let config = optional_json("data/config.json")?;
    let seed = config["master_seed"].as_i64().unwrap_or(886688);
    let mut sources = serde_json::Map::new();
    for name in [
        "src/optimizer.py",
        "src/probability.py",
        "src/play_math.py",
        "src/prizes.py",
        "src/strategies.py",
        "src/native.py",
        "Cargo.lock",
    ] {
        if Path::new(name).exists() {
            sources.insert(
                name.into(),
                json!(hex::encode(Sha256::digest(
                    fs::read(name).map_err(internal)?
                ))),
            );
        }
    }
    let epoch = json!({"history_sha256":hex::encode(Sha256::digest(fs::read("data/kl8_history.csv").map_err(internal)?)),"master_seed":seed,"image_digest":std::env::var("APP_IMAGE_DIGEST").unwrap_or_else(|_|"unrecorded_local_environment".into()),"sources":sources});
    Ok(if cached["epoch"] == epoch {
        Some(cached["body"].clone())
    } else {
        None
    })
}
fn evidence(id: &str, issue: &str, variant: &str) -> ApiResult<Option<Value>> {
    use std::io::Read;
    let id = valid_uuid(id)?;
    if !issue.bytes().all(|c| c.is_ascii_digit()) || issue.len() != 7 {
        return Err(err(404, "无效期号"));
    }
    let job = jobs(Some(&id))?;
    if job["status"] != "completed" {
        return Err(err(409, "任务尚未成功完成"));
    }
    let index = PathBuf::from(format!("data/research_runs/{id}/trace-index.sqlite3"));
    if !index.exists() {
        return Ok(None);
    }
    let payload: Vec<u8> = db(index, false)?
        .query_row("SELECT payload FROM trace WHERE issue=?1", [issue], |r| {
            r.get(0)
        })
        .optional()
        .map_err(internal)?
        .ok_or_else(|| err(404, "期号不在研究轨迹中"))?;
    let mut decoded = Vec::new();
    flate2::read::GzDecoder::new(payload.as_slice())
        .take(16 * 1024 * 1024)
        .read_to_end(&mut decoded)
        .map_err(internal)?;
    let row: Value = serde_json::from_slice(&decoded).map_err(internal)?;
    let forecast = &row["forecast"];
    let plan = &forecast["variants"][variant];
    if plan.is_null() {
        return Err(err(400, "未知消融策略"));
    }
    let contains = |key: &str, n: i64| plan[key].as_array().is_some_and(|a| a.contains(&json!(n)));
    let mut numbers = Vec::with_capacity(80);
    for n in 1..=80i64 {
        let mut scores = serde_json::Map::new();
        let mut nominators = Vec::new();
        for (name, values) in forecast["expert_scores"]
            .as_object()
            .ok_or_else(|| err(503, "轨迹缺少专家评分"))?
        {
            scores.insert(name.clone(), values[n as usize - 1].clone());
            if forecast["expert_top_k"][name]
                .as_array()
                .is_some_and(|a| a.contains(&json!(n)))
            {
                nominators.push(name.clone());
            }
        }
        // Preserve the expert order in the Python forecast, rather than JSON map ordering.
        let order = [
            "hot_number",
            "cold_number",
            "omission",
            "follow_last",
            "avoid_last_hot",
            "odd_even_balance",
            "zone_rotation",
        ];
        nominators.sort_by_key(|name| order.iter().position(|&s| s == name).unwrap_or(99));
        let pool = contains("candidate_pool", n);
        let exposure = plan["exposures"][n.to_string()].as_i64().unwrap_or(0);
        let reason = if exposure > 0 {
            "ticketed"
        } else if pool {
            "not_selected_by_ticket_objective"
        } else if contains("removed_from_fusion", n) {
            "replaced_by_rescue"
        } else {
            "below_candidate_cutoff"
        };
        numbers.push(json!({"number":n,"expert_scores":scores,"nominating_experts":nominators,"fusion_rank":plan["fusion_ranking"].as_array().and_then(|a|a.iter().position(|v|v==n)).map(|i|i+1),"in_core":contains("core",n),"rescued":contains("rescue",n),"in_candidate_pool":pool,"ticket_exposure":exposure,"reason":reason,"draw_hit":row["outcome"]["draw_numbers"].as_array().is_some_and(|a|a.contains(&json!(n)))}));
    }
    Ok(Some(
        json!({"issue":issue,"variant":variant,"tickets":plan["tickets"],"numbers":numbers}),
    ))
}
fn native(
    method: &str,
    path: &str,
    query: &str,
    headers: &HeaderMap,
    ip: &str,
    body: &[u8],
) -> ApiResult<Option<Response>> {
    let params: std::collections::HashMap<String, String> =
        serde_urlencoded::from_str(query).map_err(|_| err(422, "无效查询参数"))?;
    let response = match (method, path) {
        ("GET", "/api/backtest/optimization") => match optimization_cache()? {
            Some(v) => Json(v).into_response(),
            None => return Ok(None),
        },
        ("POST", "/api/auth/login") => login(headers, ip, body)?,
        ("GET", "/api/auth/session") => {
            let session = active(headers)?;
            Json(json!({"authenticated":session.is_some(),"csrf_token":session})).into_response()
        }
        ("POST", "/api/auth/logout") => {
            auth_db()?
                .execute(
                    "DELETE FROM sessions WHERE token=?1",
                    [hex::encode(Sha256::digest(token(headers).as_bytes()))],
                )
                .map_err(internal)?;
            let mut response = Json(json!({"authenticated":false})).into_response();
            response.headers_mut().insert(
                "set-cookie",
                HeaderValue::from_static(
                    "lottery_session=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict",
                ),
            );
            response
        }
        ("GET", "/api/config") => Json(if Path::new("data/config.json").exists() {
            read_json("data/config.json")?
        } else {
            json!({"master_seed":886688})
        })
        .into_response(),
        ("GET", "/api/draws") => {
            let rows = draws()?;
            let limit = params
                .get("limit")
                .map(|s| s.parse::<usize>())
                .transpose()
                .map_err(|_| err(422, "无效期数"))?
                .unwrap_or(20);
            Json(json!(rows
                .iter()
                .rev()
                .take(limit)
                .map(Draw::json)
                .collect::<Vec<_>>()))
            .into_response()
        }
        ("GET", "/api/records") | ("GET", "/api/summary") => {
            let pick = params
                .get("pick_n")
                .map(|s| s.parse::<i64>())
                .transpose()
                .map_err(|_| err(422, "无效玩法"))?;
            let mut records = plays()?;
            records.retain(|r| {
                pick.is_none_or(|n| r["pick_n"].as_i64() == Some(n))
                    && (path != "/api/records"
                        || params
                            .get("status")
                            .is_none_or(|s| r["status"].as_str() == Some(s)))
            });
            if path == "/api/summary" {
                Json(summary(&records)).into_response()
            } else {
                records.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
                Json(json!(records)).into_response()
            }
        }
        ("GET", "/api/overview") | ("GET", "/healthz") => {
            let rows = draws()?;
            let records = plays()?;
            if path == "/healthz" {
                Json(json!({"status":"ok","draws":rows.len(),"plans":records.len(),"data_quality":quality(&rows),"runtime":"rust"})).into_response()
            } else {
                let mut summary = summary(&records);
                for (from, to) in [
                    ("total", "total_plans"),
                    ("pending", "pending_plans"),
                    ("settled", "settled_plans"),
                ] {
                    summary[to] = summary.as_object_mut().unwrap().remove(from).unwrap();
                }
                summary.as_object_mut().unwrap().remove("win_rate");
                let year = Local::now().year();
                let next = rows
                    .last()
                    .filter(|r| r.issue[..4].parse::<i32>().unwrap() >= year)
                    .map(|r| format!("{:07}", r.issue.parse::<u32>().unwrap() + 1))
                    .unwrap_or_else(|| format!("{year}001"));
                let config = optional_json("data/config.json")?;
                Json(json!({"latest_draw":rows.last().map(Draw::json),"total_draws_cached":rows.len(),"next_issue":next,"data_quality":quality(&rows),"master_seed":config["master_seed"].as_i64().unwrap_or(886688),"summary":summary})).into_response()
            }
        }
        ("GET", "/api/operations") => {
            let mut alerts = vec![];
            let path = Path::new("data/operations.sqlite3");
            if path.exists() {
                let conn = db(path, false)?;
                let mut stmt=conn.prepare("SELECT created,kind,message,resolved FROM alerts ORDER BY rowid DESC LIMIT 20").map_err(internal)?;
                alerts=stmt.query_map([],|r|Ok(json!({"created":r.get::<_,String>(0)?,"kind":r.get::<_,String>(1)?,"message":r.get::<_,String>(2)?,"resolved":r.get::<_,i64>(3)?}))).map_err(internal)?.collect::<Result<_,_>>().map_err(internal)?;
            }
            Json(json!({"checked":Utc::now().to_rfc3339(),"states":{"sync":optional_json("data/sync-status.json")?,"publication":optional_json("data/tick-status.json")?,"backup":optional_json("backups/latest.json")?},"alerts":alerts,"confirmation_configured":Path::new("data/automation.json").exists(),"runtime":"rust","compatibility_worker":"on_demand"})).into_response()
        }
        ("GET", "/api/research/jobs") => Json(jobs(None)?).into_response(),
        ("GET", p) if p.starts_with("/api/research/runs/") && p.contains("/numbers/") => {
            let parts: Vec<_> = p[19..].split('/').collect();
            if parts.len() != 3 || parts[1] != "numbers" {
                return Err(err(404, "未找到该接口"));
            }
            match evidence(
                parts[0],
                parts[2],
                params
                    .get("variant")
                    .map(String::as_str)
                    .unwrap_or("fusion_adaptive"),
            )? {
                Some(v) => Json(v).into_response(),
                None => return Ok(None),
            }
        }
        ("GET", p) if p.starts_with("/api/research/jobs/") && !p[19..].contains('/') => {
            let id = valid_uuid(&p[19..])?;
            Json(jobs(Some(&id))?).into_response()
        }
        _ => return Ok(None),
    };
    Ok(Some(response))
}
async fn file(path: PathBuf, content_type: &str, encoding: Option<&str>) -> ApiResult<Response> {
    let file = tokio::fs::File::open(&path)
        .await
        .map_err(|_| err(404, "文件不存在"))?;
    let len = file.metadata().await.map_err(internal)?.len();
    let mut response = Body::from_stream(ReaderStream::new(file)).into_response();
    response
        .headers_mut()
        .insert("content-type", HeaderValue::from_str(content_type).unwrap());
    response.headers_mut().insert(
        "content-length",
        HeaderValue::from_str(&len.to_string()).unwrap(),
    );
    if let Some(encoding) = encoding {
        response
            .headers_mut()
            .insert("content-encoding", HeaderValue::from_str(encoding).unwrap());
    }
    Ok(response)
}
async fn files(path: &str) -> ApiResult<Option<Response>> {
    let page = match path {
        "/" => Some("index"),
        "/reviews" | "/trials" | "/research" | "/pools" => Some(&path[1..]),
        _ => None,
    };
    let (target, mime, encoding) = if let Some(page) = page {
        (
            PathBuf::from(format!("src/web/static/{page}.html")),
            "text/html; charset=utf-8",
            None,
        )
    } else if let Some(name) = path.strip_prefix("/static/") {
        if name
            .split('/')
            .any(|s| s == ".." || s == "." || s.contains('%') || s.contains('\\'))
        {
            return Err(err(404, "文件不存在"));
        }
        let root = fs::canonicalize("src/web/static").map_err(internal)?;
        let path = fs::canonicalize(root.join(name)).map_err(|_| err(404, "文件不存在"))?;
        if !path.starts_with(root) {
            return Err(err(404, "文件不存在"));
        }
        let mime = if name.ends_with(".js") {
            "application/javascript"
        } else if name.ends_with(".css") {
            "text/css"
        } else {
            "application/octet-stream"
        };
        (path, mime, None)
    } else if let Some(rest) = path.strip_prefix("/api/recommendations/files/") {
        let name = rest.strip_suffix(".tsr").unwrap_or(rest);
        let parts: Vec<_> = name
            .strip_suffix(".json")
            .unwrap_or("")
            .split('/')
            .collect();
        let issue = |s: &str| s.len() == 7 && s.bytes().all(|b| b.is_ascii_digit());
        let identity = |s: &str| {
            s.len() == 32
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        };
        let allowed = match parts.as_slice() {
            ["daily", i] => issue(i),
            ["interactive", i, id] => issue(i) && identity(id),
            ["reviews", i, id] => issue(i) && (issue(id) || identity(id)),
            ["corrections", i, name] => {
                issue(i)
                    && name.split_once("-v2-").is_some_and(|(id, tag)| {
                        (issue(id) || identity(id))
                            && (tag == "nominal"
                                || (tag.len() == 64
                                    && tag
                                        .bytes()
                                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())))
                    })
            }
            _ => false,
        };
        if !allowed {
            return Err(err(404, "文件不存在"));
        }
        let root = PathBuf::from("data/recommendations");
        let target = root.join(rest);
        let resolved = fs::canonicalize(&target).map_err(|_| err(404, "文件不存在"))?;
        if !resolved.starts_with(fs::canonicalize(root).map_err(internal)?) {
            return Err(err(404, "文件不存在"));
        }
        (
            resolved,
            if rest.ends_with(".tsr") {
                "application/timestamp-reply"
            } else {
                "application/json"
            },
            None,
        )
    } else if let Some(rest) = path.strip_prefix("/api/research/runs/") {
        let parts: Vec<_> = rest.split('/').collect();
        if parts.len() != 2 {
            return Ok(None);
        }
        let id = valid_uuid(parts[0])?;
        if !matches!(parts[1], "report.json" | "trace.jsonl" | "trace.jsonl.gz") {
            return Err(err(404, "文件不存在"));
        }
        match jobs(Some(&id)) {
            Ok(job) if job["status"] != "completed" => return Err(err(409, "任务尚未成功完成")),
            Err((code, _)) if code == StatusCode::NOT_FOUND => (),
            Err(e) => return Err(e),
            _ => (),
        }
        let mut target = PathBuf::from(format!("data/research_runs/{id}/{}", parts[1]));
        let mut encoding = None;
        if parts[1] == "trace.jsonl" && !target.exists() {
            target = target.with_extension("jsonl.gz");
            encoding = Some("gzip");
        }
        (
            target,
            if parts[1] == "report.json" {
                "application/json"
            } else if parts[1].ends_with("gz") {
                "application/gzip"
            } else {
                "application/x-ndjson"
            },
            encoding,
        )
    } else {
        return Ok(None);
    };
    file(target, mime, encoding).await.map(Some)
}
async fn bridge(
    state: &App,
    method: &str,
    path: &str,
    query: &str,
    headers: &HeaderMap,
    ip: &str,
    body: &[u8],
) -> ApiResult<Response> {
    let interactive = (method == "POST" && path == "/api/plans/generate")
        || (method == "GET"
            && (path == "/api/recommendations/issues"
                || path.starts_with("/api/recommendations/issues/")
                || path.starts_with("/api/recommendations/frozen-pools/")));
    let _permit = if interactive {
        // Let ordinary interactions wait for the shared worker without increasing memory use.
        let _queued = state
            .interactive_queue
            .try_acquire()
            .map_err(|_| err(503, COMPUTE_BUSY))?;
        tokio::time::timeout(INTERACTIVE_WAIT, state.compute.acquire())
            .await
            .map_err(|_| err(503, COMPUTE_BUSY))?
            .map_err(|_| err(503, COMPUTE_BUSY))?
    } else {
        state
            .compute
            .try_acquire()
            .map_err(|_| err(503, COMPUTE_BUSY))?
    };
    let payload = json!({"method":method,"path":path,"query":query,"headers":headers.iter().filter_map(|(k,v)|v.to_str().ok().map(|v|(k.as_str(),v))).collect::<Vec<_>>(),"client":ip,"body":STANDARD.encode(body)});
    let mut guard = state.compatibility.lock().await;
    if let Some(worker) = guard.as_mut() {
        if worker.last_used.elapsed() >= Duration::from_secs(14)
            || worker.child.try_wait().map_err(internal)?.is_some()
        {
            *guard = None;
        }
    }
    if guard.is_none() {
        let mut child = Command::new(&state.python)
            .args(["-m", "src.web.bridge", "--serve"])
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(internal)?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        *guard = Some(Worker {
            child,
            input,
            output,
            last_used: std::time::Instant::now(),
        });
    }
    // An HTTP request can disappear at any await. Keep the worker owned by
    // this exchange so cancellation kills it instead of leaving an unread
    // reply in the shared pipe for the next request.
    let mut worker = guard.take().unwrap();
    let mut line = String::new();
    let request = async {
        worker
            .input
            .write_all(format!("{payload}\n").as_bytes())
            .await?;
        worker.output.read_line(&mut line).await
    };
    match tokio::time::timeout(Duration::from_secs(300), request).await {
        Ok(Ok(n)) if n > 0 => (),
        _ => {
            return Err(err(503, "兼容计算任务超时或已退出，请重试"));
        }
    }
    worker.last_used = std::time::Instant::now();
    let output: Value = serde_json::from_str(&line).map_err(internal)?;
    let body = STANDARD
        .decode(output["body"].as_str().unwrap_or(""))
        .map_err(internal)?;
    let mut response = (
        StatusCode::from_u16(output["status"].as_u64().unwrap_or(500) as u16)
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        body,
    )
        .into_response();
    if let Some(headers) = output["headers"].as_array() {
        for pair in headers {
            if let (Some(k), Some(v)) = (pair[0].as_str(), pair[1].as_str()) {
                if let (Ok(k), Ok(v)) = (
                    axum::http::HeaderName::try_from(k),
                    HeaderValue::from_str(v),
                ) {
                    response.headers_mut().append(k, v);
                }
            }
        }
    }
    *guard = Some(worker);
    Ok(response)
}
async fn dispatch(
    State(state): State<App>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response {
    let method = request.method().as_str().to_owned();
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or("").to_owned();
    let headers = request.headers().clone();
    let ip = addr.ip().to_string();
    let result = async {
        let body = to_bytes(request.into_body(), 1_048_576)
            .await
            .map_err(|_| err(413, "请求体超过1MB"))?;
        let _permit = state
            .native
            .clone()
            .try_acquire_owned()
            .map_err(|_| err(503, "服务繁忙，请稍后重试"))?;
        let method_copy = method.clone();
        let path_copy = path.clone();
        let query_copy = query.clone();
        let headers_copy = headers.clone();
        let ip_copy = ip.clone();
        let body_copy = body.clone();
        let response = tokio::task::spawn_blocking(move || {
            let _permit = _permit;
            protect(&method_copy, &path_copy, &headers_copy, &ip_copy)?;
            native(
                &method_copy,
                &path_copy,
                &query_copy,
                &headers_copy,
                &ip_copy,
                &body_copy,
            )
        })
        .await
        .map_err(internal)??;
        if let Some(response) = response {
            return Ok(response);
        }
        if method == "GET" {
            if let Some(response) = files(&path).await? {
                return Ok(response);
            }
        }
        // Only known compatibility routes can start a Python process.
        let allowed = matches!(
            (method.as_str(), path.as_str()),
            (
                "GET",
                "/api/backtest/optimization"
                    | "/api/research/config"
                    | "/api/research/power"
                    | "/api/research/confirmations"
            ) | (
                "POST",
                "/api/config"
                    | "/api/plans/generate"
                    | "/api/records"
                    | "/api/records/settle"
                    | "/api/draws/sync"
                    | "/api/backtest/custom"
                    | "/api/research/evaluate"
                    | "/api/research/jobs"
            )
        ) || (method == "DELETE" && path.starts_with("/api/records/"))
            || (method == "POST"
                && path.starts_with("/api/research/jobs/")
                && path.ends_with("/cancel"))
            || (method == "GET"
                && (path.starts_with("/api/recommendations/")
                    || path.starts_with("/api/research/confirmations/")
                    || (path.starts_with("/api/research/runs/") && path.contains("/numbers/"))));
        if !allowed {
            return Err(err(404, "未找到该接口"));
        }
        bridge(&state, &method, &path, &query, &headers, &ip, &body).await
    }
    .await;
    let mut response = match result {
        Ok(r) => r,
        Err((status, message)) => (status, Json(json!({"detail":message}))).into_response(),
    };
    for (key, value) in [
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "same-origin"),
        ("x-frame-options", "SAMEORIGIN"),
    ] {
        response
            .headers_mut()
            .insert(key, HeaderValue::from_static(value));
    }
    if path.starts_with("/api/auth") {
        response
            .headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
    }
    if response.status() == StatusCode::TOO_MANY_REQUESTS {
        response
            .headers_mut()
            .insert("retry-after", HeaderValue::from_static("300"));
    }
    response
}
async fn job_supervisor(state: App) {
    loop {
        if let Ok(mut guard) = state.compatibility.try_lock() {
            if let Some(worker) = guard.as_mut() {
                if worker.child.try_wait().ok().flatten().is_some() {
                    *guard = None;
                }
            }
        }
        let pending = tokio::task::spawn_blocking(|| {
            jobs(None)
                .ok()
                .and_then(|v| {
                    v.as_array().map(|rows| {
                        rows.iter()
                            .any(|r| r["status"] == "queued" || r["status"] == "running")
                    })
                })
                .unwrap_or(false)
        })
        .await
        .unwrap_or(false);
        if pending {
            match Command::new(&state.python)
                .args(["-m", "src.web.bridge", "jobs"])
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("OMP_NUM_THREADS", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .kill_on_drop(true)
                .spawn()
            {
                Ok(mut child) => {
                    if let Err(e) = child.wait().await {
                        eprintln!("job worker: {e}");
                    }
                }
                Err(e) => eprintln!("job spawn: {e}"),
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}
async fn shutdown() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("SIGTERM");
        tokio::select! {_=tokio::signal::ctrl_c()=>(),_=term.recv()=>()};
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("healthcheck") {
        use tokio::io::AsyncReadExt;
        let result = tokio::time::timeout(Duration::from_secs(4), async {
            let mut conn = tokio::net::TcpStream::connect("127.0.0.1:8000").await?;
            conn.write_all(
                b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await?;
            let mut response = [0; 64];
            let n = conn.read(&mut response).await?;
            Ok::<_, io::Error>(n >= 12 && response.starts_with(b"HTTP/1.1 200"))
        })
        .await;
        if !matches!(result, Ok(Ok(true))) {
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("init-admin") {
        return initialize_admin();
    }
    fs::create_dir_all("data")?;
    initialize_admin()?;
    {
        let conn = auth_db().map_err(|(_, e)| io::Error::other(e))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, csrf TEXT NOT NULL, expires REAL NOT NULL); CREATE TABLE IF NOT EXISTS limits (key TEXT PRIMARY KEY, started REAL, count INTEGER);").map_err(io::Error::other)?;
    }
    let state = App {
        python: std::env::var("LOTTERY_PYTHON").unwrap_or_else(|_| "python".into()),
        compute: Arc::new(Semaphore::new(1)),
        interactive_queue: Arc::new(Semaphore::new(INTERACTIVE_QUEUE)),
        native: Arc::new(Semaphore::new(16)),
        compatibility: Arc::new(Mutex::new(None)),
    };
    let supervisor = tokio::spawn(job_supervisor(state.clone()));
    let host = std::env::var("LOTTERY_BIND").unwrap_or_else(|_| "0.0.0.0:8000".into());
    let listener = tokio::net::TcpListener::bind(&host).await?;
    eprintln!("lottery-k8 Rust service listening on {host}");
    let app = Router::new().fallback(dispatch).with_state(state);
    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown())
    .await;
    supervisor.abort();
    result
}

#[cfg(test)]
mod bridge_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn queued_review_recovers_after_a_cancelled_exchange() {
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let directory = std::env::temp_dir().join(format!(
            "lottery-bridge-cancel-{}-{}",
            std::process::id(),
            now()
        ));
        fs::create_dir(&directory).unwrap();
        let _cleanup = Scratch(directory.clone());
        let gate = directory.join("started");
        let program = directory.join("worker");
        fs::write(
            &program,
            format!(
                r#"#!/usr/bin/env python3
import base64,json,sys,time
from pathlib import Path
for line in sys.stdin:
    request=json.loads(line)
    if request['path']=='/first':
        Path({}).write_text('started')
        time.sleep(2)
    body=base64.b64encode(json.dumps({{'path':request['path']}}).encode()).decode()
    print(json.dumps({{'status':200,'headers':[],'body':body}}),flush=True)
"#,
                serde_json::to_string(&gate).unwrap()
            ),
        )
        .unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        let app = App {
            python: program.to_string_lossy().into_owned(),
            compute: Arc::new(Semaphore::new(1)),
            interactive_queue: Arc::new(Semaphore::new(INTERACTIVE_QUEUE)),
            native: Arc::new(Semaphore::new(16)),
            compatibility: Arc::new(Mutex::new(None)),
        };
        let first_app = app.clone();
        let first = tokio::spawn(async move {
            bridge(
                &first_app,
                "GET",
                "/first",
                "",
                &HeaderMap::new(),
                "127.0.0.1",
                b"",
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while !gate.exists() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        let headers = HeaderMap::new();
        let queued = bridge(
            &app,
            "GET",
            "/api/recommendations/issues",
            "",
            &headers,
            "127.0.0.1",
            b"",
        );
        tokio::pin!(queued);
        assert!(tokio::time::timeout(Duration::from_millis(30), &mut queued)
            .await
            .is_err());
        first.abort();
        let _ = first.await;
        let response = queued.await.unwrap();
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap()["path"],
            "/api/recommendations/issues"
        );
    }
}
