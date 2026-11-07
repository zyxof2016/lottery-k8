# 研究评估、冻结与确认实验

从项目 README 迁出，正文未改，仅调整文档内链接。研究与日常选号分开记录，历史回放不会生成或修改真实投注记录。

网页导航新增“研究评估”，也可直接打开 `/research`。研究与原有日常选号分别记录，历史回放不会生成或修改真实投注记录。

七个专家输出完整80号排序评分：热号、冷号、遗漏、跟随上期、排除上期后选热号、奇偶补偿、区间轮动。研究评分接口独立于旧版只输出单号的 `Strategy.predict`，并对同分号码使用固定种子排序。

默认比较28组策略：7组单专家、等权/自适应融合、全部专家救援/随机救援、权重扰动、7组移除专家、7组单专家救援和2组构票权衡端点。所有组候选数、单式注数及预算相同；移除专家组仅用此前数据重新学习剩余专家权重。救援用固定名额替换候选，不增加候选总量。

```bash
# 安装运行与测试依赖
pip install -r requirements-dev.txt

# 先用默认配置回放warmup之后的前120期；输出目录必须不存在
python main.py research evaluate --limit 120 --output data/research_runs/first

# 全历史滚动评估，可使用示例配置；仍属于探索性历史回放
python main.py research evaluate --config examples/research.json --output data/research_runs/full

# 从轨迹中展开某一期全部80个号码的评分、来源、救援、入票及开奖命中
# 将期号替换为report.json中first_issue或该报告范围内的期号
python main.py research inspect --trace data/research_runs/first/trace.jsonl --issue 2021036 --variant rescue_all

python -m unittest discover -s tests -v
```

每日冻结的计算加速、主推荐选择规则与不可覆盖约束见[冻结推荐算法说明](freeze-policy.md)。未来主方案随原始档案封存；已冻结期不重算、不补写。

以提高实际选号准确度为目标的三类新预测模型、1999期严格滚动结果及未通过替换验证的原因，见[选号准确度验证](number-accuracy.md)。研究候选不接入线上默认推荐。

最新一期的漏号归因、同池2000期构票验证及下一期真实签署的研究票组，见[2026279期复盘与2026280期研究留档](archive/review-20261021.md)。

2026280期事前研究候选的真实结果、号码池与票组差异，以及发布顺序校验和重复冻结修复，见[2026280期实际候选复盘](archive/review-20261022.md)。页面 `/trials#prospective-review` 可查看原始号码、80号顺序、同预算对照，并将研究池加入持久保存的交集分析；单期结果不触发默认模型切换。

每次评估保存两个文件：

| 文件 | 内容 |
|---|---|
| `report.json` | Top-K命中、precision/recall、效应与区间、时间稳定性、配对消融、相关性、权重诊断与构票权衡 |
| `trace.jsonl` | 每期完整80号评分、专家Top-K、融合排名、核心/救援候选、被替换号码、最终票组、每号曝光和事后开奖标签 |

权重只使用此前已产生的逐期专家表现，在固定频率重新学习，并向等权收缩。每条轨迹记录数据截止期与权重训练截止期；当前期开奖在该期预测交付后才参与未来权重更新。

均匀候选基线的平均命中数为 `K/4`，分布为超几何分布。票组随机基线在每期统一置换整套票组的号码标签，保留成本、票面大小、注间重叠与每号曝光次数。随机重复次数不会增加真实开奖样本量。

统计单位是“开奖期”。所有策略使用同一组循环时间块bootstrap索引，输出配对效应、单项95%区间、近似中心化bootstrap p值、Holm家族错误率校正和BY探索性FDR指标。默认163项登记比较进入同一校正族；不足两个时间块时不输出推断区间或p值。`bootstrap_repeats`决定p值分辨率，重复数过低时，校正后无法达到显著性。稀有大奖和非平稳序列仍可能使区间不稳定；本次校正不能补偿此前或未登记的试验。

专家相关矩阵的有效维数只用于描述冗余，不能解读为独立预测信息源的数量。构票证据权重取0、默认值、1作固定比较；不会根据测试窗口奖金自动挑选最优权重。选十浮动头奖只记录命中事件，不计入固定奖金。

## 冻结与开奖前留痕

先确认实际期号及开奖前截止时间，准备 `schedule.csv`，列名为 `issue,deadline`。期号须为严格递增的7位数字，时间须带时区，例如 `+08:00`；所有截止时间须在冻结时刻之后，确认期不得包含已知开奖。确认期长度应根据最小有意义效应和检验功效确定，短窗口可能只有描述统计价值。

```bash
# 冻结配置、完整确认日程、代码、Python/依赖版本、历史数据摘要和比较规则
python main.py research freeze --config examples/research.json --schedule schedule.csv --registry data/confirmations/run1

# 每期在日程截止时间前运行；替换为日程中真实期号
python main.py research publish --registry data/confirmations/run1 --issue TARGET_ISSUE

# 校验协议与发布记录的内容摘要、版本、时间和摘要链
python main.py research verify --registry data/confirmations/run1

# 窗口全部结束且全部开奖数据已同步后，一次性生成确认报告
python main.py research confirm --registry data/confirmations/run1 --output data/confirmations/result1.json
```

确认只结算保存的预测，不会事后重新生成号码。漏发期号会列入报告，不能静默删除；缺失发布的报告只能作为诊断。确认结果在协议目录内不可覆盖地保存，再次确认返回原报告，开奖结果变更时拒绝重新检验。代码、运行环境或冻结历史被修改也会阻止继续。

这是本地完整性审计，截止时间由操作人提供，未独立核验。本地文件、哈希链和系统时钟均不能单独证明内容生成于开奖前；正式发布应将冻结协议及每期发布包的摘要留存在可独立核验的时间记录中。系统不会自动对外发送或发布。

研究API提供 `GET /api/research/config`、`POST /api/research/evaluate`、报告/轨迹下载，以及 `GET /api/research/runs/{run_id}/numbers/{issue}?variant=...` 号码漏斗查询。网页评估每次最多2000期，同一进程同时执行一个任务。原有服务仍为单机共享数据工具，未增加用户账号隔离。

## 后台研究、校准与确认

`POST /api/research/jobs` 返回202及任务ID，`GET /api/research/jobs` 查看历史和进度，
`POST /api/research/jobs/{id}/cancel` 请求取消。单个评估器运行持久队列，重启后的进行中任务标记中断。
完成轨迹存为 gzip 导出与按期索引的压缩 SQLite 行，可直接检查80号证据。
`kind` 可选 `evaluate`、`sensitivity`、`calibrate`。敏感性分析冻结单因素网格并跨全部网格比较做 Holm 校正。

固定奖金随机期望改用超几何边际与期望线性性精确计算，任意奖随机基线保留MC标准误。
短窗口纯 bootstrap 曾在空模型模拟下产生过多误报；现使用时间块 t 检验与 bootstrap 的保守 p 值及区间包络。
占期望奖金至少5%的奖档若预期事件不足20，固定奖金增量只显示效应大小，不输出推断性区间或显著性。
零样本变异亦不进行推断。全部登记比较仍计入校正族；模拟校准结果不能保证真实开奖机制。

```bash
python main.py research calibrate --output /tmp/null.json --simulations 200 --periods 120 --full-pipeline-runs 5
python main.py research sensitivity --output /tmp/sensitivity.json --limit 120
python main.py research power --effect 0.2
```

例如Top-K=30、最小增量0.2个号码/期、功效80%、163项保守比较，正态规划约需1764期，短确认窗口会标记功效不足。
可信冻结增加 `--trusted --effect 0.2`，日程CSV除 `issue,deadline` 外须提供 `official_url,official_sha256`。
公告须来自允许的福彩官方HTTPS站点，含对应期号、日期，发布截止早于北京时间21:00。
协议保留公告证据，并冻结完整Python依赖版本、代码/静态资源摘要、容器镜像摘要。
协议和逐期发布包须获取 FreeTSA RFC3161 时间戳，使用随代码固定的根证书验证签名、摘要及签名时间。
时间戳服务故障时不能声称可信发布，可用 `research stamp --file 路径` 在截止前重试；过期不能补发。
`/api/research/confirmations` 及其制品接口提供公开审计下载。
未提供有效未来日程时不会创建假确认窗口，也不会把历史回放改称确认结果。
