# 地震危险性模型 v2.1.1 — 单镜像（前端构建 + 后端运行时）
# 构建：docker build -t earthquake-hazard:2.1 .
# 运行：docker run -p 8000:8000 -v "$(pwd)/data:/app/data" earthquake-hazard:2.1
# 说明：后端单端口同时托管 API 与前端 dist，无需单独的 web 容器。
#
# 国内网络建议换源（不改 Dockerfile 即可）：
#   docker build \
#     --build-arg NPM_REGISTRY=https://registry.npmmirror.com \
#     --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple \
#     --build-arg APT_MIRROR=mirrors.aliyun.com \
#     -t earthquake-hazard:2.1 .

# ---------- 前端构建 ----------
FROM node:22-alpine AS web
ARG NPM_REGISTRY=https://registry.npmjs.org
WORKDIR /web
RUN npm config set registry "$NPM_REGISTRY"
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 运行时 ----------
FROM python:3.13-slim
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG APT_MIRROR=deb.debian.org
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    PIP_INDEX_URL=${PIP_INDEX_URL}
WORKDIR /app

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi; \
    apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY run.py ./
COPY --from=web /web/dist ./frontend/dist

RUN mkdir -p data
EXPOSE 8000
CMD ["python", "run.py"]
