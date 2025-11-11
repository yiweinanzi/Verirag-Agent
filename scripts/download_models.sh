#!/bin/bash
# 下载模型脚本 (使用 HF Mirror)

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 使用 HF Mirror 加速下载
export HF_ENDPOINT=https://hf-mirror.com

# 模型目录固定为项目下的 models 目录
MODEL_DIR="$PROJECT_ROOT/models"

echo "========================================="
echo "VeriRAG 模型下载"
echo "========================================="
echo "项目根目录: $PROJECT_ROOT"
echo "模型目录: $MODEL_DIR"
echo "使用镜像: $HF_ENDPOINT"
echo "========================================="

# 创建模型目录
mkdir -p "$MODEL_DIR"

# 安装 huggingface-cli (如果未安装)
if ! command -v huggingface-cli &> /dev/null; then
    echo "安装 huggingface-cli..."
    pip install -U huggingface_hub
fi

# 下载函数
download_model() {
    local model_name=$1
    local model_path="$MODEL_DIR/$(basename $model_name)"
    
    echo ""
    echo "下载模型: $model_name"
    echo "保存到: $model_path"
    
    if [ -d "$model_path" ]; then
        echo "模型已存在，跳过下载"
    else
        huggingface-cli download "$model_name" \
            --local-dir "$model_path" \
            --local-dir-use-symlinks False
        echo "✓ 下载完成: $model_name"
    fi
}

# 1. Embedding 模型
echo ""
echo "========================================="
echo "1. 下载 Embedding 模型"
echo "========================================="

# BGE 中文 Embedding (默认)
download_model "BAAI/bge-base-zh-v1.5"

# Qwen3 Embedding (最新, 高性能)
download_model "Qwen/Qwen3-Embedding-8B"

# 多语言 Embedding
download_model "BAAI/bge-m3"

# 2. Reranker 模型
echo ""
echo "========================================="
echo "2. 下载 Reranker 模型"
echo "========================================="

# BGE Reranker
download_model "BAAI/bge-reranker-v2-m3"

# Qwen3 Reranker (最新, 高性能)
download_model "Qwen/Qwen3-Reranker-8B"

# 3. LLM 模型 (可选)
echo ""
echo "========================================="
echo "3. 下载 LLM 模型 (可选)"
echo "========================================="

read -p "是否下载 Qwen2.5-7B-Instruct? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    download_model "Qwen/Qwen2.5-7B-Instruct"
fi

read -p "是否下载 Qwen2.5-14B-Instruct? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    download_model "Qwen/Qwen2.5-14B-Instruct"
fi

# 4. Llama Guard 3 (安全模型)
echo ""
echo "========================================="
echo "4. 下载 Llama Guard 3"
echo "========================================="

read -p "是否下载 Llama-Guard-3-8B? (需要 Meta 授权) (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    download_model "meta-llama/Llama-Guard-3-8B"
fi

# 5. ColBERT (可选)
echo ""
echo "========================================="
echo "5. 下载 ColBERT 模型 (可选)"
echo "========================================="

read -p "是否下载 ColBERTv2? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    download_model "colbert-ir/colbertv2.0"
fi

echo ""
echo "========================================="
echo "模型下载完成!"
echo "========================================="
echo ""
echo "已下载的模型:"
ls -lh "$MODEL_DIR"
echo ""
echo "更新配置文件 configs/app.yaml 以使用本地模型:"
echo "  轻量级方案:"
echo "    embedding_model: models/bge-base-zh-v1.5"
echo "    reranker_model: models/bge-reranker-v2-m3"
echo ""
echo "  高性能方案 (Qwen3, 推荐):"
echo "    embedding_model: models/Qwen3-Embedding-8B"
echo "    reranker_model: models/Qwen3-Reranker-8B"
echo ""

