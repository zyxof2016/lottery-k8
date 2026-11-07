# 部署、安全与运维

从项目 README 迁出，正文未改。Rust 服务的构建与回滚见 [Rust 迁移说明](rust-migration.md)。

## 1. 本地启动
```bash
python main.py web --port 8000
```
启动后在浏览器打开：`http://127.0.0.1:8000`

## 2. 云服务器 / VPS 部署（三种方式任选）

### 方式 A：Docker Compose 一键部署（最推荐，简单干净）
```bash
# 后台启动并持久化存储开奖与方案数据
docker compose up -d

# 查看日志
docker compose logs -f
```

服务器已有 Nginx 时，可设置 `BIND_ADDRESS=127.0.0.1 PORT=8000 docker compose up -d --build`，再将对应站点反向代理到 `http://127.0.0.1:8000`。研究评估可能超过一分钟，代理的 `proxy_read_timeout` 建议为 `600s`。数据始终存放在宿主机 `data/`，容器使用 UID 1000，需要该目录的写权限；升级时保留该目录。容器包含健康检查、自动重启和日志轮转。

### 方式 B：Linux 快速一键脚本
```bash
chmod +x deploy.sh
./deploy.sh
```

### 方式 C：Systemd 系统守护进程（开机自启）
```bash
# 将 systemd/lotter-k8.service 复制到系统目录
sudo cp systemd/lotter-k8.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable lotter-k8
sudo systemctl start lotter-k8
```


## 事务、权限与概率

方案库首次读取时自动从 `data/play_predictions.json` 导入同名 `.sqlite3`，保留原 JSON。
SQLite WAL 事务统一 CLI/Web 去重；号码及票组顺序不影响身份，重复票的购买倍数保留。
收益仅扣除已结算成本，待开奖成本单列；中奖方案数与不同中奖期数分别显示。
固定奖金为规则表参考金额，不含选十浮动头奖及官方可能的当期奖额调整。

网页写操作必须登录管理员，并校验同源请求、会话和 CSRF；登录及写入有持久化频率限制。
首次启动 Rust 服务（或执行 `lottery-server init-admin`）自动生成管理员，密码写入权限600的 `data/admin-password.txt`，默认账号 `admin`。
生产设置 `LOTTERY_REQUIRE_HTTPS=1`、`LOTTERY_TRUST_PROXY=1`，仅通过受信任反向代理访问应用。
跨域写入默认关闭。生产 IP HTTPS 使用 Let's Encrypt 短期证书，需定时续期并重载 nginx。

头奖按实际票组重叠计算：最多18个不同票使用容斥，完全不重叠票组有解析式；更大重叠票明确显示概率上下界。
复式/胆拖使用精确组合公式。任意奖按实际完整票组模拟，附样本数、种子、MC标准误和95%模拟区间。
这些是均匀开奖假设下的概率，不表示历史模型获得预测优势。前端资源已固定版本并保存在本地。

## 自动任务与健康检查

自动发布配置示例：`data/automation.json` 内容为
`{"registry":"confirmations/已冻结的目录名","lead_minutes":60}`。
每5分钟执行 `python -m src.operations tick`，截止前核对数据新鲜度及紧邻期号；遗漏或失败记录在操作告警中。
每晚执行 `python -m src.operations sync` 分页补齐缓存并自动结算，官方结果冲突或缺期会停止写入。
`GET /healthz` 检查数据及存储，`GET /api/operations` 查看同步、发布、备份和告警状态。

## 备份与恢复

```bash
python -m src.operations backup --data data --destination /安全目录/backups
python -m src.operations restore --archive /安全目录/backups/data-某时刻.tar.gz --destination /新的恢复目录
```

备份通过SQLite在线备份API创建一致快照，完成后在临时目录实际解压、校验全文件摘要和数据库完整性，成功后才发布备份。
保留最近14份，备份目录权限700、压缩包600。生产每天备份，服务升级前另外保留旧版本、配置和数据。
恢复只允许新目录；切换服务前应检查恢复结果。回滚旧JSON版本前需导出当前SQLite方案，防止丢失升级后的写入。
