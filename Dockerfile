FROM rust:1.94.1-slim-bookworm@sha256:cf9dd0ec73e75f827fe59123fff9dc65af1a1c8363c3c31ee8d7f8ad0b6a5fb2 AS rust-build
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY rust/ ./rust/
RUN cargo build --release --locked

# Rust 常驻服务；Python 兼容任务按需启动并在完成后退出。
FROM python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1

WORKDIR /app

# 避免 Python 缓冲输出
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 复制依赖文件并安装
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# 复制代码与前端静态文件
COPY main.py .
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY examples/ ./examples/
COPY README.md .
COPY Cargo.toml Cargo.lock ./
COPY rust/ ./rust/
COPY --from=rust-build /build/target/release/lottery-server ./lottery-server
COPY --from=rust-build /build/target/release/liblottery_core.so ./liblottery_core.so

# 业务数据由宿主机挂载，镜像中不包含开奖或投注记录。
RUN groupadd --gid 1000 lottery \
    && useradd --uid 1000 --gid lottery --no-create-home --shell /usr/sbin/nologin lottery \
    && mkdir -p /app/data \
    && chown lottery:lottery /app/data

USER lottery

# 暴露 Web 端口
EXPOSE 8000

# 数据持久化挂载卷
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/app/lottery-server", "healthcheck"]

# 启动 Web 网页服务
CMD ["/app/lottery-server"]
