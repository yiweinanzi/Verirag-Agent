#!/bin/bash
# 运行所有评测

set -e

CONFIG_FILE="${1:-configs/eval.yaml}"
OUTPUT_DIR="${2:-data/eval/results}"

echo "========================================="
echo "VeriRAG 评测套件"
echo "========================================="
echo "配置文件: $CONFIG_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "========================================="

# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误: 配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 运行评测
echo "开始运行评测..."
python -m packages.evalsuite.runner \
    --config "$CONFIG_FILE" \
    --output "$OUTPUT_DIR" \
    --verbose

echo "========================================="
echo "评测完成!"
echo "结果保存在: $OUTPUT_DIR"
echo "========================================="

# 生成报告
if [ "$3" == "--report" ]; then
    echo "生成评测报告..."
    python scripts/generate_report.py \
        --results-dir "$OUTPUT_DIR" \
        --output "$OUTPUT_DIR/report.html"
    echo "报告已生成: $OUTPUT_DIR/report.html"
fi

