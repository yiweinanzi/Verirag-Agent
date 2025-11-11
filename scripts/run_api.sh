#!/bin/bash
# 启动 VeriRAG API 服务

set -e

echo "========================================="
echo "启动 VeriRAG API 服务"
echo "========================================="

# 检查配置文件
if [ ! -f "configs/app.yaml" ]; then
    echo "错误: 配置文件不存在: configs/app.yaml"
    exit 1
fi

# 创建必要的目录
mkdir -p logs data/processed data/raw

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export PYTHONUNBUFFERED=1

# 启动方式选择
MODE="${1:-dev}"

if [ "$MODE" == "dev" ]; then
    echo "开发模式启动 (带热重载)..."
    uvicorn apps.rag_api.main:app \
        --host 0.0.0.0 \
        --port 8000 \
        --reload \
        --log-level info
        
elif [ "$MODE" == "prod" ]; then
    echo "生产模式启动..."
    uvicorn apps.rag_api.main:app \
        --host 0.0.0.0 \
        --port 8000 \
        --workers 4 \
        --log-level warning
        
elif [ "$MODE" == "docker" ]; then
    echo "Docker 模式启动..."
    cd deploy
    docker-compose up -d
    echo "服务已启动，访问 http://localhost:8000"
    echo "Grafana: http://localhost:3000 (admin/admin)"
    
else
    echo "未知模式: $MODE"
    echo "用法: $0 [dev|prod|docker]"
    exit 1
fi

