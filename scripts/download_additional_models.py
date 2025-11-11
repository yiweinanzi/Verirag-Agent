#!/usr/bin/env python3
"""
下载额外模型: Llama Guard 3 和 ColBERT v2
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
print("VeriRAG 额外模型下载")
print("=" * 60)
print(f"模型目录: {MODEL_DIR}")
print(f"使用镜像: {os.environ['HF_ENDPOINT']}")
print("=" * 60)

# 创建模型目录
MODEL_DIR.mkdir(exist_ok=True)

# 定义要下载的模型
MODELS = [
    {
        "repo_id": "meta-llama/Llama-Guard-3-8B",
        "local_dir": "Llama-Guard-3-8B",
        "description": "Llama Guard 3 安全模型 (~16GB)",
    },
    {
        "repo_id": "colbert-ir/colbertv2.0",
        "local_dir": "colbertv2.0",
        "description": "ColBERT v2 检索模型 (~440MB)",
    },
]


def download_model(repo_id, local_dir, description):
    """下载单个模型"""
    local_path = MODEL_DIR / local_dir
    
    print(f"\n{'='*60}")
    print(f"下载模型: {repo_id}")
    print(f"描述: {description}")
    print(f"保存到: {local_path}")
    print(f"{'='*60}")
    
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
        print(f"\n✓ 下载完成: {repo_id}")
        return True
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return False


def main():
    """主函数"""
    
    print("\n开始下载额外模型...")
    print("-" * 60)
    
    success_count = 0
    
    for model_info in MODELS:
        if download_model(
            model_info["repo_id"],
            model_info["local_dir"],
            model_info["description"]
        ):
            success_count += 1
    
    # 完成
    print("\n" + "=" * 60)
    print("模型下载完成!")
    print("=" * 60)
    print(f"成功: {success_count}/{len(MODELS)}")
    print()
    
    # 显示所有已下载的模型
    print("所有已下载的模型:")
    print("-" * 60)
    
    for item in sorted(MODEL_DIR.iterdir()):
        if item.is_dir() and not item.name.startswith('.'):
            # 计算大小
            total_size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
            size_gb = total_size / (1024**3)
            if size_gb >= 1:
                print(f"  ✓ {item.name:<30} ({size_gb:.2f} GB)")
            else:
                size_mb = total_size / (1024**2)
                print(f"  ✓ {item.name:<30} ({size_mb:.0f} MB)")
    
    print()


if __name__ == "__main__":
    main()

