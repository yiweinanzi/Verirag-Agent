FROM python:3.10-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .
COPY pyproject.toml .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY apps/ ./apps/
COPY packages/ ./packages/
COPY configs/ ./configs/

# 创建必要的目录
RUN mkdir -p logs data/processed data/raw

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "apps.rag_api.main:app", "--host", "0.0.0.0", "--port", "8000"]

