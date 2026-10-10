# 快乐8 科学量化决策系统 - 轻量化容器镜像
FROM python:3.10-slim

WORKDIR /app

# 避免 Python 缓冲输出
ENV PYTHONUNBUFFERED=1

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制代码与前端静态文件
COPY main.py .
COPY src/ ./src/
COPY data/ ./data/

# 暴露 Web 端口
EXPOSE 8000

# 数据持久化挂载卷
VOLUME ["/app/data"]

# 启动 Web 网页服务
CMD ["python", "main.py", "web", "--host", "0.0.0.0", "--port", "8000"]
