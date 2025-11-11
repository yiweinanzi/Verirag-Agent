#!/bin/bash
# VeriRAG-Agent 安装脚本

set -e

echo "========================================="
echo "VeriRAG-Agent 安装"
echo "========================================="

# 检查 Python 版本
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python 版本: $PYTHON_VERSION"

# 检查是否在虚拟环境中
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo ""
    echo "警告: 未检测到虚拟环境"
    echo "建议创建虚拟环境:"
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo ""
    read -p "是否继续安装? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 升级 pip
echo ""
echo "升级 pip..."
pip install --upgrade pip

# 安装依赖
echo ""
echo "安装依赖..."
if [ -f "pyproject.toml" ]; then
    echo "使用 pyproject.toml 安装..."
    pip install -e .
elif [ -f "requirements.txt" ]; then
    echo "使用 requirements.txt 安装..."
    pip install -r requirements.txt
else
    echo "错误: 未找到 pyproject.toml 或 requirements.txt"
    exit 1
fi

# 创建必要的目录
echo ""
echo "创建目录结构..."
mkdir -p data/raw data/processed data/eval logs

# 复制环境变量模板
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        echo ""
        echo "创建 .env 文件..."
        cp .env.example .env
        echo "请编辑 .env 文件填入实际配置"
    fi
fi

# 测试安装
echo ""
echo "测试安装..."
python scripts/test_setup.py

echo ""
echo "========================================="
echo "安装完成!"
echo "========================================="
echo ""
echo "下一步:"
echo "  1. 编辑 .env 文件配置环境变量"
echo "  2. 编辑 configs/app.yaml 配置应用"
echo "  3. 准备数据到 data/raw/"
echo "  4. 运行 GraphRAG 索引: bash scripts/ingest_graph.sh"
echo "  5. 启动服务: bash scripts/run_api.sh dev"
echo ""

