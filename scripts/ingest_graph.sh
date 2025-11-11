#!/bin/bash
# GraphRAG 数据摄取脚本

set -e

# 默认参数
INPUT_DIR="${1:-data/raw}"
OUTPUT_DIR="${2:-data/processed/graphrag}"
COMMUNITY_LEVEL="${3:-2}"

echo "========================================="
echo "VeriRAG GraphRAG 数据摄取"
echo "========================================="
echo "输入目录: $INPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "社区层级: $COMMUNITY_LEVEL"
echo "========================================="

# 检查输入目录
if [ ! -d "$INPUT_DIR" ]; then
    echo "错误: 输入目录不存在: $INPUT_DIR"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 检查是否安装了 graphrag
if ! command -v graphrag &> /dev/null; then
    echo "警告: graphrag 命令未找到，尝试使用 Python 模块..."
    GRAPHRAG_CMD="python -m graphrag"
else
    GRAPHRAG_CMD="graphrag"
fi

# 初始化 GraphRAG (如果需要)
if [ ! -f "$OUTPUT_DIR/settings.yaml" ]; then
    echo "初始化 GraphRAG..."
    mkdir -p "$OUTPUT_DIR"
    cd "$OUTPUT_DIR"
    $GRAPHRAG_CMD init --root .
    cd -

    # 更新配置文件,指向输入目录
    if [ -f "$OUTPUT_DIR/settings.yaml" ]; then
        # 使用绝对路径
        ABS_INPUT_DIR=$(cd "$INPUT_DIR" && pwd)
        echo "更新配置文件,输入目录: $ABS_INPUT_DIR"
        # 简单替换 input 配置
        sed -i "s|input:.*|input:|" "$OUTPUT_DIR/settings.yaml"
        sed -i "/^input:/a\  base_dir: \"$ABS_INPUT_DIR\"" "$OUTPUT_DIR/settings.yaml"
    fi
fi

# 运行索引
echo "开始构建知识图谱..."
$GRAPHRAG_CMD index \
    --root "$OUTPUT_DIR" \
    --verbose

echo "========================================="
echo "GraphRAG 索引完成!"
echo "输出位置: $OUTPUT_DIR"
echo "========================================="

# 可选: 导出到数据库
if [ "$4" == "--export-db" ]; then
    echo "导出到数据库..."
    python scripts/export_graph_to_db.py \
        --graphrag-dir "$OUTPUT_DIR" \
        --db-path "data/processed/graphrag.db"
fi

