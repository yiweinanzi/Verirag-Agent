#!/usr/bin/env python3
"""
下载模型脚本 (Python 版本)
"""

import os
import sys
from pathlib import Path

# 设置 HF Mirror
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("安装 huggingface_hub...")
    os.system("pip install -U huggingface_hub -q")
    from huggingface_hub import snapshot_download

# 获取项目根目录
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "models"

print("=" * 60)
print("VeriRAG 模型下载 (Python)")
print("=" * 60)
print(f"项目根目录: {PROJECT_ROOT}")
print(f"模型目录: {MODEL_DIR}")
print(f"使用镜像: {os.environ['HF_ENDPOINT']}")
print("=" * 60)

# 创建模型目录
MODEL_DIR.mkdir(exist_ok=True)

# 定义模型列表
MODELS = {
    "embedding": [
        ("BAAI/bge-base-zh-v1.5", "bge-base-zh-v1.5", "Embedding (轻量级)"),
        ("BAAI/bge-m3", "bge-m3", "Embedding (多语言)"),
        ("Qwen/Qwen3-Embedding-8B", "Qwen3-Embedding-8B", "Embedding (Qwen3) ⭐"),
    ],
    "reranker": [
        ("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3", "Reranker (标准)"),
        ("Qwen/Qwen3-Reranker-8B", "Qwen3-Reranker-8B", "Reranker (Qwen3) ⭐"),
    ],
    "llm": [
        ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", "LLM 7B"),
        ("Qwen/Qwen2.5-14B-Instruct", "Qwen2.5-14B-Instruct", "LLM 14B"),
    ],
}


def download_model(repo_id, local_dir, description):
    """下载单个模型"""
    local_path = MODEL_DIR / local_dir
    
    print(f"\n下载模型: {repo_id}")
    print(f"描述: {description}")
    print(f"保存到: {local_path}")
    
    if local_path.exists() and any(local_path.iterdir()):
        print("✓ 模型已存在，跳过下载")
        return True
    
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_path),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"✓ 下载完成: {repo_id}")
        return True
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False


def main():
    """主函数"""
    
    # 1. 下载 Embedding 模型
    print("\n" + "=" * 60)
    print("1. 下载 Embedding 模型")
    print("=" * 60)
    
    for repo_id, local_dir, desc in MODELS["embedding"]:
        download_model(repo_id, local_dir, desc)
    
    # 2. 下载 Reranker 模型
    print("\n" + "=" * 60)
    print("2. 下载 Reranker 模型")
    print("=" * 60)
    
    for repo_id, local_dir, desc in MODELS["reranker"]:
        download_model(repo_id, local_dir, desc)
    
    # 3. 询问是否下载 LLM
    print("\n" + "=" * 60)
    print("3. 下载 LLM 模型 (可选)")
    print("=" * 60)
    
    response = input("是否下载 Qwen2.5-7B-Instruct? (y/n) [n]: ").strip().lower()
    if response == 'y':
        download_model(*MODELS["llm"][0])
    
    response = input("是否下载 Qwen2.5-14B-Instruct? (y/n) [n]: ").strip().lower()
    if response == 'y':
        download_model(*MODELS["llm"][1])
    
    # 完成
    print("\n" + "=" * 60)
    print("模型下载完成!")
    print("=" * 60)
    print("\n已下载的模型:")
    
    for item in MODEL_DIR.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            # 计算大小
            total_size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
            size_gb = total_size / (1024**3)
            print(f"  ✓ {item.name} ({size_gb:.2f} GB)")
    
    print("\n更新配置文件 configs/app.yaml 以使用本地模型:")
    print("  轻量级方案:")
    print("    embedding_model: models/bge-base-zh-v1.5")
    print("    reranker_model: models/bge-reranker-v2-m3")
    print("\n  高性能方案 (Qwen3, 推荐):")
    print("    embedding_model: models/Qwen3-Embedding-8B")
    print("    reranker_model: models/Qwen3-Reranker-8B")
    print()


if __name__ == "__main__":
    main()

