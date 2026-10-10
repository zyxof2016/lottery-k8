# 快乐8选1预测程序

基于**组合数学与假设检验**的快乐8选1分析框架，拒绝用历史数据过拟合来制造虚假高命中率。

## 核心结论（请先读）

| 指标 | 数值 |
|------|------|
| 选1理论命中率 | **25%**（20÷80） |
| 能否稳定超过 50% | **不能** |
| 单注期望收益 | **-0.85 元**（投 2 元，中得 4.6 元） |

快乐8每期从 80 个号码中**随机**开出 20 个。选1玩法只需你选的 1 个号码出现在这 20 个里即中奖。

在公平随机前提下，**任意单个号码的命中概率恒为 25%**，与历史开奖无关。任何声称"选1命中率稳定超过 50%"的方案，本质上是以下之一：

1. **误解玩法**（例如把"选10中5"的指标当成选1）
2. **小样本偶然**（投 10 期中了 6 期 ≠ 有预测能力）
3. **历史过拟合**（用过去数据调参，回测好看但未来失效）
4. **直接造假**

本程序**不做**冷热号分析、遗漏值追踪、机器学习拟合等"预测"手段。

## 程序做什么

1. **理论分析** — 用组合数学证明选1概率上限
2. **蒙特卡洛模拟** — 纯随机模拟，验证命中率收敛于 25%
3. **诚实预测** — 密码学安全随机选号（理论最优策略）
4. **严格回测** — walk-forward 无前视偏差，用真实数据验证任何策略都无法稳定超 50%
5. **统计检验** — 二项检验判断观测命中率是否显著偏离理论值

## 快速开始

```bash
pip install -r requirements.txt

# 1. 查看理论分析
python main.py theory

# 2. 蒙特卡洛模拟 10 万期
python main.py simulate -n 100000

# 3. 拉取官方开奖数据（可能需要网络环境支持）
python main.py fetch -c 200

# 4. 对真实历史数据做严格回测
python main.py backtest -d data/kl8_history.csv

# 5. 生成选1预测并自动记录（同一期号结果固定）
python main.py predict --issue 2025150

# 可选：设置自己的主种子（写入 data/config.json）
python main.py predict --issue 2025150 --seed 123456

# 6. 查看历史预测记录与命中率
python main.py history

# 7. 开奖后结算待定期号
python main.py settle
```

## 选1～选10 统一玩法（单式多注 / 复式 / 胆拖）

支持三种投注形态，均可追溯、可回测：

| 玩法 | 说明 | 示例 |
|------|------|------|
| 单式多注 | N 组不重叠的选K单式 | `--mode single --bets 5` |
| 复式多号 | 选 M 个号展开为 C(M,K) 注 | `--mode compound --pool 11` |
| 胆拖 | 胆码固定 + 拖码组合 | `--mode dantuo --bankers 2 --drags 10` |

```bash
# 方案对比（选十）
python main.py plan --pick 10

# 生成并记录（守号固定，可复现）
python main.py predict-play --pick 10 --mode compound --pool 11 --issue 2026154
python main.py predict-play --pick 4 --mode single --bets 5 --issue 2026154
python main.py predict-play --pick 7 --mode dantuo --bankers 2 --drags 10 --issue 2026154

# 历史回测
python main.py backtest-play --pick 10
python main.py backtest-play --pick 4 --mode compound --pool 5

# 开奖结算与查看
python main.py settle-play
python main.py history-play --pick 10
```

记录保存在 `data/play_predictions.json`。同一期号+玩法+策略不会覆盖，便于长期验证。


## 结构与覆盖数学优化器（提高命中率）

不依赖任何伪造的历史拟合，利用组合覆盖与风险分散原理：

- **选十分散单式11注 (22元)**：相比复式11号，头奖概率提升 **+15%**，任意奖见奖率从 **26.5% 跃升至 69.9%**。
- **8注全盘无死角覆盖 (16元)**：100%覆盖全盘80个号码，开奖号必在票中，见奖率 **59.1%**。
- **杠铃对冲组合 (16元)**：5注选十追头奖 + 3注选四稳回血。

```bash
# 运行优化分析与1974期回测
python main.py optimize --budget 22

# 生成8注全盘覆盖方案
python main.py optimize --plan-type full_coverage_8

# 生成杠铃对冲方案
python main.py optimize --plan-type barbell_hedge
```

## 🌐 Web 网页版（支持手机浏览器与云服务器部署）

为了免除每次在终端敲命令的繁琐操作，系统内置了**免编译、现代化响应式的 Web 网页版**。支持在手机或电脑浏览器中：
- 🎯 **一键智能推荐选号**（5注选十不重叠、11注分散单式、选九10码/11码、杠铃对冲等一键直达，支持复制打单文本）
- 📊 **我的方案追踪与对奖中心**（直观展示彩票红球、当期开奖后**命中号码自动变金黄高光**、中奖金额与胜率看板一目了然）
- 🎱 **福彩官方开奖同步**（一键从福彩官网同步最新开奖红球）
- 🧪 **全周期 1974 期在线回测分析**
- ⚙️ **主随机种子管理**

### 1. 本地启动
```bash
python main.py web --port 8000
```
启动后在浏览器打开：`http://127.0.0.1:8000`

### 2. 云服务器 / VPS 部署（三种方式任选）

#### 方式 A：Docker Compose 一键部署（最推荐，简单干净）
```bash
# 后台启动并持久化存储开奖与方案数据
docker compose up -d

# 查看日志
docker compose logs -f
```

#### 方式 B：Linux 快速一键脚本
```bash
chmod +x deploy.sh
./deploy.sh
```

#### 方式 C：Systemd 系统守护进程（开机自启）
```bash
# 将 systemd/lotter-k8.service 复制到系统目录
sudo cp systemd/lotter-k8.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable lotter-k8
sudo systemctl start lotter-k8
```


## 项目结构

```
lotter-k8/
├── main.py              # CLI 入口
├── src/
│   ├── math_model.py    # 组合数学模型
│   ├── simulator.py     # 蒙特卡洛模拟
│   ├── strategies.py    # 诚实预测策略（无历史拟合）
│   ├── backtest.py      # walk-forward 回测
│   ├── stats.py         # 假设检验
│   ├── fetcher.py       # 官方数据获取
│   └── prediction_store.py  # 预测记录持久化与跟踪
└── data/
    ├── kl8_history.csv  # 开奖历史
    └── predictions.json # 预测记录
```

## 为什么随机选号是最优策略？

在公平彩票中，每个号码被开出的概率相等。不存在"更可能开出"的号码。

- 均匀随机选号 → 长期命中率 25%
- 固定一个号 → 长期命中率 25%
- 追冷热号 → 长期命中率仍 25%（且回测中的"优势"是过拟合假象）

**没有任何选号策略能改变 25% 这个数学事实。**

## 关于"短期内超过 50%"

仅投注 7 期，就有约 5% 的概率偶然达到 ≥50% 命中率。这不代表预测有效——样本越大，结果越回归 25%。

运行 `python main.py simulate` 可以看到 10 万期模拟的命中率稳定在 25% 附近。

## 理性购彩

彩票是负期望游戏，本程序旨在帮助理解概率，而非鼓励投注。请理性购彩，切勿沉迷。
