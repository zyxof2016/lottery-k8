# Rust 迁移与性能验证

常驻 HTTP 服务使用 Rust / Axum，负责静态文件、账号登录、会话、CSRF、开奖读取、方案读取、盈亏汇总、任务状态、报告流式下载与号码漏斗。SQLite 表、CSV、Cookie、API 路径和 HTTPS 反向代理入口保持兼容。

专家评分、构票、批量结算、实际票组概率模拟和时间块 bootstrap 使用 Rust 计算内核，通过同步 C ABI 接入原有研究流程。NumPy 继续产生原来的随机数，以保留种子、同分排序、救援通道与统计输出。浮点 JSON 解析启用 `float_roundtrip`，避免号码证据的精度损失。

抓取、生成方案、复杂回测、审计签章等兼容流程仍使用 Python。交互进程最多一个，空闲 15 秒退出；研究进程最多一个，清空持久任务队列后退出。重启时中断任务明确标记，排队任务继续执行。Rust 服务有界限流；计算繁忙时返回 503，不无限增加进程或内存。新版本并非完全移除 Python，研究运行期间仍需 NumPy/SciPy 内存。

## 构建与运行

```bash
cargo build --release --locked
LOTTERY_PYTHON=/path/to/venv/bin/python target/release/lottery-server
# 或保留原命令；找到 Rust 二进制后会 exec 到 Rust 服务。
python main.py web --host 0.0.0.0 --port 8000
docker compose up -d --build
```

`LOTTERY_BIND` 默认 `0.0.0.0:8000`。认证及代理环境变量沿用原部署。Python 不再监听 HTTP，也不做认证：Rust 完成会话、CSRF、同源和限频检查后，才把计算请求经私有 stdin/stdout 桥交给 `src.web.bridge`；`LOTTERY_NATIVE=0` 可以关闭 Rust 内核，供对照验证使用。Docker 使用固定摘要的 Rust 1.94.1 构建镜像、提交的 Cargo.lock 和原 Python 哈希锁文件。

## 验证与复现

```bash
cargo test --release --locked
cargo clippy --release --locked -- -D warnings
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python scripts/benchmark_rust.py
```

内核基准在隔离进程中各运行三次，记录中位耗时、完整结果 SHA-256 与进程峰值 RSS。完整 120 期 OOS 也检查统计结果与权重的 SHA-256。迁移期的 Web 基准（`scripts/benchmark_web.py`，Python 网页服务删除后已移除）使用相同数据与 1 CPU / 512 MiB 容器，记录常驻内存、任务后内存、空闲退出后的内存、100 次请求的中位与 p95 延迟，以及生成方案的冷启动/热请求耗时。原始 JSON 写入 `benchmarks/results/`，该目录不进入业务数据备份或 Git。

2026-10-12 本机内核基准：评分约 2.19 倍、构票 7.52 倍、结算 5.11 倍、bootstrap 3.32 倍、概率模拟 1.83 倍、完整 120 期 OOS 1.55 倍。所有对比输出 SHA-256 一致；整套研究任务峰值 RSS 约 138 MiB，迁移主要减少空闲常驻内存，不能将内核加速倍数等同于所有接口或所有服务器的加速倍数。

同机 1 CPU / 512 MiB 容器对照：任务后空闲内存从 102.1 MiB 降至 4.254 MiB（约减少 96%），概览接口中位延迟从 17.10 ms 降至 1.88 ms，p95 从 42.53 ms 降至 2.20 ms。方案生成首次请求从约 0.57 s 增至 1.47 s，热请求中位耗时从 0.71 s 降至 0.20 s；这是 15 秒空闲退出与科学运行时冷启动之间的取舍。研究任务执行中的峰值内存暂未明显下降。

研究报告继续留存源文件、Cargo 源码与锁文件、运行环境和镜像摘要。既有冻结协议需要沿用其原镜像执行，不能跨版本继续冻结协议。旧镜像、部署目录及升级前一致性备份用于回滚。

实现所用接口参照 [Axum 官方文档](https://docs.rs/axum/0.8.9/axum/) 与 [Tokio 进程管理文档](https://docs.rs/tokio/1.52.3/tokio/process/struct.Command.html)。
