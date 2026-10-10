#!/usr/bin/env bash
# ==============================================================================
# 快乐8 科学量化与投注决策系统 - Linux 服务器一键部署与启动脚本
# ==============================================================================
set -e

echo "=== [1/4] 检查系统 Python 环境 ==="
if ! command -v python3 &> /dev/null; then
    echo "错误: 未检测到 python3，请先安装 Python 3.10+ (例如: sudo apt update && sudo apt install -y python3 python3-pip python3-venv)"
    exit 1
fi

echo "=== [2/4] 创建并激活虚拟环境 venv ==="
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "虚拟环境 venv 创建成功"
fi
source venv/bin/activate

echo "=== [3/4] 安装 / 更新依赖包 ==="
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "=== [4/4] 准备完成，启动 Web 服务 ==="
PORT=${PORT:-8000}
echo "服务即将运行在: http://0.0.0.0:${PORT}"
echo "后台常驻可使用: nohup python main.py web --host 0.0.0.0 --port ${PORT} > web.log 2>&1 &"
echo "或者使用 Docker 部署: docker compose up -d"
echo "--------------------------------------------------"

python main.py web --host 0.0.0.0 --port "${PORT}"
