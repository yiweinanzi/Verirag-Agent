#!/bin/bash
# VeriRAG 快速开始脚本

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo "========================================="
echo "VeriRAG-Agent 快速开始"
echo "========================================="
echo "项目目录: $PROJECT_ROOT"
echo ""

# 步骤 1: 检查 Python 环境
echo "步骤 1/6: 检查 Python 环境"
echo "-----------------------------------------"
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python 版本: $PYTHON_VERSION"

if [[ -z "$VIRTUAL_ENV" ]]; then
    echo "⚠️  建议使用虚拟环境"
    read -p "是否创建虚拟环境? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        python3 -m venv venv
        source venv/bin/activate
        echo "✓ 虚拟环境已创建并激活"
    fi
fi

# 步骤 2: 安装依赖
echo ""
echo "步骤 2/6: 安装依赖"
echo "-----------------------------------------"
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "✓ 依赖安装完成"

# 步骤 3: 下载模型
echo ""
echo "步骤 3/6: 下载模型"
echo "-----------------------------------------"
echo "选择要下载的模型:"
echo "  1) 轻量级 (bge-base-zh-v1.5 + bge-reranker-v2-m3) ~2.6GB"
echo "  2) 高性能 (Qwen3-Embedding-8B + Qwen3-Reranker-8B) ~32GB ⭐推荐"
echo "  3) 全部下载"
echo "  4) 跳过 (稍后手动下载)"
read -p "请选择 [1-4]: " -n 1 -r
echo

case $REPLY in
    1)
        echo "下载轻量级模型..."
        export HF_ENDPOINT=https://hf-mirror.com
        huggingface-cli download BAAI/bge-base-zh-v1.5 --local-dir models/bge-base-zh-v1.5 --local-dir-use-symlinks False
        huggingface-cli download BAAI/bge-reranker-v2-m3 --local-dir models/bge-reranker-v2-m3 --local-dir-use-symlinks False

        # 更新配置
        sed -i 's|model_name: "BAAI/bge-base-zh-v1.5"|model_name: "models/bge-base-zh-v1.5"|' configs/app.yaml
        sed -i 's|model: "BAAI/bge-reranker-v2-m3"|model: "models/bge-reranker-v2-m3"|' configs/app.yaml
        echo "✓ 轻量级模型下载完成"
        ;;
    2)
        echo "下载 Qwen3 高性能模型 (最新)..."
        export HF_ENDPOINT=https://hf-mirror.com
        huggingface-cli download Qwen/Qwen3-Embedding-8B --local-dir models/Qwen3-Embedding-8B --local-dir-use-symlinks False
        huggingface-cli download Qwen/Qwen3-Reranker-8B --local-dir models/Qwen3-Reranker-8B --local-dir-use-symlinks False

        # 更新配置
        sed -i 's|model_name: "BAAI/bge-base-zh-v1.5"|model_name: "models/Qwen3-Embedding-8B"|' configs/app.yaml
        sed -i 's|model: "BAAI/bge-reranker-v2-m3"|model: "models/Qwen3-Reranker-8B"|' configs/app.yaml
        echo "✓ Qwen3 高性能模型下载完成"
        ;;
    3)
        echo "下载所有模型..."
        bash scripts/download_models.sh
        echo "✓ 所有模型下载完成"
        ;;
    4)
        echo "⊘ 跳过模型下载"
        ;;
    *)
        echo "无效选择，跳过模型下载"
        ;;
esac

# 步骤 4: 创建目录结构
echo ""
echo "步骤 4/6: 创建目录结构"
echo "-----------------------------------------"
mkdir -p data/raw data/processed data/eval logs models
touch data/raw/.gitkeep data/processed/.gitkeep data/eval/.gitkeep logs/.gitkeep
echo "✓ 目录结构创建完成"

# 步骤 5: 配置环境变量
echo ""
echo "步骤 5/6: 配置环境变量"
echo "-----------------------------------------"
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "✓ .env 文件已创建"
    echo "⚠️  请编辑 .env 文件填入实际配置 (如 API Key)"
else
    echo "✓ .env 文件已存在"
fi

# 步骤 6: 测试安装
echo ""
echo "步骤 6/6: 测试安装"
echo "-----------------------------------------"
python scripts/test_setup.py

echo ""
echo "========================================="
echo "快速开始完成!"
echo "========================================="
echo ""
echo "下一步:"
echo "  1. 准备数据到 data/raw/ 目录"
echo "  2. 构建 GraphRAG 索引:"
echo "     bash scripts/ingest_graph.sh"
echo "  3. 启动服务:"
echo "     bash scripts/run_api.sh dev"
echo "  4. 测试 API:"
echo "     curl -X POST http://localhost:8000/query \\"
echo "       -H 'Content-Type: application/json' \\"
echo "       -d '{\"query\": \"测试问题\"}'"
echo ""
echo "文档:"
echo "  - README.md - 项目概述"
echo "  - docs/models.md - 模型配置指南"
echo "  - docs/datasets.md - 数据集指南"
echo ""

