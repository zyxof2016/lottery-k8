# 快乐8 选号、留档与复盘系统

基于**组合数学与假设检验**的快乐8分析框架，拒绝用历史数据过拟合来制造虚假高命中率。

## 核心结论（请先读）

快乐8每期从80个号码中随机开出20个。在公平随机前提下：

| 指标 | 数值 |
|------|------|
| 任意单个号码命中率 | **25%**（20÷80），与历史开奖无关 |
| 能否稳定超过50% | **不能** |
| 选1单注期望收益 | **-0.85元**（投2元，中得4.6元） |

项目已做过的所有选号模型验证都没有找到可靠优势；能优化的只有**预算内的票组结构**（覆盖多少不同号码、回本概率、头奖触达），且所有结构的期望都为负。完整结论见 [已验证结论](docs/findings.md)。

彩票是负期望游戏，本程序旨在帮助理解概率，而非鼓励投注。请理性购彩，切勿沉迷。

## 主流程

```text
同步开奖 → 生成预算内票组 → 开奖前冻结留档 → 开奖后结算 → 累计复盘
```

1. **同步开奖**：从福彩官方拉取开奖号与官方奖额，写入 `data/kl8_history.csv`。
2. **生成票组**：首页手工生成选1～选10 的单式多注、复式、胆拖；覆盖优先、回本优先、头奖优先等结构方案只在每日冻结与持续跟踪中出现。
3. **冻结留档**：开奖前把主推荐、票组、号码并集、配置和数据截止做摘要并加时间戳。已冻结期不重算、不补写。规则见 [冻结策略](docs/freeze-policy.md)。
4. **结算**：按期号选择对应奖表（见 [奖表与目标](docs/prize-rules-and-objectives.md)），优先使用官方基础奖额。
5. **复盘**：只汇总实际冻结档案，与同预算均匀对照比较。说明见 [推荐留档与复盘](docs/recommendation-reviews.md)、[持续复盘](docs/live-review.md)。

| 页面 | 内容 |
| --- | --- |
| `/pools` | 当期实际冻结号码池、成本与对奖。80号排序和小池校准在研究标签中 |
| `/reviews` | 单期复盘：主推荐、逐注对奖、方案对照、号码池交集 |
| `/trials` | 持续跟踪：实际冻结多期成绩、11号与头奖试验、事前研究候选 |
| `/research` | 研究结论：已结束研究的结论汇总、覆盖目标计算、运行新评估 |

研究评估独立于主流程，用于检验新模型，结果不会改写真实记录。见 [研究评估](docs/research.md)。

完整复式预设沿用所选的守号/换号机制；生成后可查看精确奖级分布并直接回测。[选9复10与选10复11专项核对](docs/complete-compound.md)记录最新滚动比较及其未通过替换门槛的结果。

首页提供选九10码及选十11码两个完整复式快捷入口，自定义玩法可以展开。[按玩法取号研究](docs/prize-pool-recommendation.md)保留复现方法与结果，2036期对照未通过替换门槛。

`/pools`支持[小池优先](docs/minimum-pool.md)：默认最多20球，按同样号码数比较命中与密度；24种算法各有独立修正候选和历史校准前缀。球数不足以达到参考目标时明确显示封顶及漏号情况，未通过验证的候选不替换原排序。

## 快速开始

```bash
pip install -r requirements.txt
cargo build --release --locked     # 网页服务只有 Rust 一种实现

python main.py web --port 8000     # 浏览器打开 http://127.0.0.1:8000
```

常用命令：

```bash
python main.py fetch -c 200                                        # 拉取开奖
python main.py research evaluate --limit 120 --output data/research_runs/first
```

生成方案、保存、结算和回测都在网页中完成；命令行只有 `fetch`、`web`、`research`。主种子写在 `data/config.json`（默认 `886688`），同种子同期号结果固定。

测试：

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
cargo test --release --locked
```

## 架构

常驻 Web 服务是 Rust / Axum（`target/release/lottery-server`），`python main.py web` 找到该二进制后会切换过去；评分、构票、结算、概率模拟和 bootstrap 走 Rust 计算内核。抓取、生成方案、复杂回测等仍由 Python 进程按需执行，空闲后退出。见 [Rust 迁移说明](docs/rust-migration.md)。

| 层 | 位置 |
|---|---|
| CLI 入口 | `main.py` |
| 概率、奖表、票组展开与结算 | `src/play_math.py`、`src/prizes.py`、`src/probability.py`、`src/math_model.py` |
| 构票与结构优化 | `src/optimizer.py`、`src/play_plans.py`、`src/coverage_*.py`、`src/pool_cover.py` |
| 冻结、档案、复盘 | `src/recommendations.py`、`src/freeze_policy.py`、`src/live_review.py` |
| 数据与存储 | `src/fetcher.py`、`src/play_store.py`、`src/storage.py` |
| 研究流水线 | `src/research/` |
| 运维任务 | `src/operations.py` |
| Web | `rust/src/main.rs`（常驻服务）、`src/web/`（Python 兼容后端与静态页面） |
| Rust 计算内核 | `rust/src/lib.rs`，经 `src/native.py` 调用 |

## 文档

- [已验证结论](docs/findings.md)：所有专项研究的最终结论
- [研究评估、冻结与确认实验](docs/research.md)
- [部署、安全与运维](docs/operations.md)：Docker、反向代理、权限、自动任务、备份恢复
- [Rust 迁移说明](docs/rust-migration.md)
- 专题：[冻结策略](docs/freeze-policy.md) · [奖表与目标](docs/prize-rules-and-objectives.md) · [覆盖优先](docs/coverage-budget.md) · [覆盖目标](docs/coverage-targets.md) · [小池围选](docs/pool-coverage.md) · [集中构票](docs/concentration.md) · [预算增量](docs/budget-increments.md) · [11号池回本](docs/compound11-return.md) · [11号池覆盖](docs/pool11-coverage.md) · [头奖目标](docs/jackpot-goal.md) · [号码池交集](docs/pool-intersection.md) · [多池交叉验证](docs/cross-pool-validation.md) · [排名质量](docs/rank-quality.md) · [选号准确度](docs/number-accuracy.md) · [推荐留档与复盘](docs/recommendation-reviews.md) · [持续复盘](docs/live-review.md)
- [逐期复盘、部署与故障记录](docs/archive/)
