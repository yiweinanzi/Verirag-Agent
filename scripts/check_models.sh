#!/bin/bash
# 检查已下载的模型

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MODEL_DIR="$PROJECT_ROOT/models"

echo "========================================="
echo "VeriRAG 模型检查"
echo "========================================="
echo "模型目录: $MODEL_DIR"
echo ""

# 检查模型目录是否存在
if [ ! -d "$MODEL_DIR" ]; then
    echo "❌ 模型目录不存在: $MODEL_DIR"
    echo ""
    echo "请先下载模型:"
    echo "  bash scripts/download_models.sh"
    exit 1
fi

# 定义模型列表
declare -A MODELS=(
    ["bge-base-zh-v1.5"]="Embedding (轻量级)"
    ["bge-m3"]="Embedding (多语言)"
    ["Qwen3-Embedding-8B"]="Embedding (Qwen3最新) ⭐"
    ["bge-reranker-v2-m3"]="Reranker (标准)"
    ["Qwen3-Reranker-8B"]="Reranker (Qwen3最新) ⭐"
    ["Qwen2.5-7B-Instruct"]="LLM 7B"
    ["Qwen2.5-14B-Instruct"]="LLM 14B"
    ["Qwen2.5-32B-Instruct"]="LLM 32B"
    ["Llama-Guard-3-8B"]="安全模型"
    ["colbertv2.0"]="ColBERT"
)

echo "已下载的模型:"
echo "-----------------------------------------"

total_size=0
model_count=0

for model_name in "${!MODELS[@]}"; do
    model_path="$MODEL_DIR/$model_name"
    
    if [ -d "$model_path" ]; then
        # 计算模型大小
        size=$(du -sh "$model_path" 2>/dev/null | cut -f1)
        size_bytes=$(du -sb "$model_path" 2>/dev/null | cut -f1)
        total_size=$((total_size + size_bytes))
        model_count=$((model_count + 1))
        
        # 检查是否有模型文件
        has_files=false
        if ls "$model_path"/*.bin >/dev/null 2>&1 || \
           ls "$model_path"/*.safetensors >/dev/null 2>&1 || \
           ls "$model_path"/*.gguf >/dev/null 2>&1 || \
           ls "$model_path"/model.* >/dev/null 2>&1; then
            has_files=true
        fi
        
        if [ "$has_files" = true ]; then
            echo "  ✓ $model_name"
            echo "    类型: ${MODELS[$model_name]}"
            echo "    大小: $size"
        else
            echo "  ⚠️  $model_name (目录存在但可能不完整)"
            echo "    类型: ${MODELS[$model_name]}"
            echo "    大小: $size"
        fi
        echo ""
    fi
done

echo "-----------------------------------------"
echo "统计:"
echo "  已下载模型数: $model_count"

# 转换总大小为人类可读格式
if [ $total_size -gt 1073741824 ]; then
    total_size_gb=$(awk "BEGIN {printf \"%.2f\", $total_size / 1073741824}")
    echo "  总大小: ${total_size_gb}GB"
elif [ $total_size -gt 1048576 ]; then
    total_size_mb=$(awk "BEGIN {printf \"%.2f\", $total_size / 1048576}")
    echo "  总大小: ${total_size_mb}MB"
else
    total_size_kb=$(awk "BEGIN {printf \"%.2f\", $total_size / 1024}")
    echo "  总大小: ${total_size_kb}KB"
fi

echo ""

# 检查配置文件中使用的模型
echo "配置文件检查:"
echo "-----------------------------------------"

CONFIG_FILE="$PROJECT_ROOT/configs/app.yaml"

if [ -f "$CONFIG_FILE" ]; then
    echo "检查 configs/app.yaml 中的模型配置..."
    echo ""
    
    # 提取 embedding 模型
    embedding_model=$(grep -A 10 "dense:" "$CONFIG_FILE" | grep "model_name:" | head -1 | sed 's/.*model_name: *"\(.*\)".*/\1/')
    if [ -n "$embedding_model" ]; then
        echo "  Embedding 模型: $embedding_model"
        
        # 检查是否是本地路径
        if [[ "$embedding_model" == models/* ]]; then
            model_basename=$(basename "$embedding_model")
            if [ -d "$MODEL_DIR/$model_basename" ]; then
                echo "    状态: ✓ 已下载"
            else
                echo "    状态: ❌ 未下载"
            fi
        else
            echo "    状态: 使用在线模型"
        fi
    fi
    
    # 提取 reranker 模型
    reranker_model=$(grep -A 5 "reranker:" "$CONFIG_FILE" | grep "model:" | head -1 | sed 's/.*model: *"\(.*\)".*/\1/')
    if [ -n "$reranker_model" ]; then
        echo "  Reranker 模型: $reranker_model"
        
        # 检查是否是本地路径
        if [[ "$reranker_model" == models/* ]]; then
            model_basename=$(basename "$reranker_model")
            if [ -d "$MODEL_DIR/$model_basename" ]; then
                echo "    状态: ✓ 已下载"
            else
                echo "    状态: ❌ 未下载"
            fi
        else
            echo "    状态: 使用在线模型"
        fi
    fi
    
    # 提取 LLM 模型
    llm_model=$(grep -A 5 "^model:" "$CONFIG_FILE" | grep "name:" | head -1 | sed 's/.*name: *"\(.*\)".*/\1/')
    if [ -n "$llm_model" ]; then
        echo "  LLM 模型: $llm_model"
        
        # 检查是否是本地路径
        if [[ "$llm_model" == models/* ]]; then
            model_basename=$(basename "$llm_model")
            if [ -d "$MODEL_DIR/$model_basename" ]; then
                echo "    状态: ✓ 已下载"
            else
                echo "    状态: ❌ 未下载"
            fi
        else
            echo "    状态: 使用在线/API 模型"
        fi
    fi
else
    echo "❌ 配置文件不存在: $CONFIG_FILE"
fi

echo ""
echo "========================================="
echo "检查完成!"
echo "========================================="

