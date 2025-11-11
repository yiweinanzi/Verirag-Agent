#!/usr/bin/env python3
"""
下载评测数据集脚本 (Python 版本)
"""

import os
import sys
from pathlib import Path

# 设置 HF Mirror
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

try:
    from datasets import load_dataset
except ImportError:
    print("安装 datasets 库...")
    os.system("pip install datasets -q")
    from datasets import load_dataset

# 获取项目根目录
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data" / "datasets"

print("=" * 60)
print("VeriRAG 数据集下载")
print("=" * 60)
print(f"数据目录: {DATA_DIR}")
print(f"使用镜像: {os.environ['HF_ENDPOINT']}")
print("=" * 60)

# 创建数据目录
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 定义数据集列表
DATASETS = [
    {
        "name": "CMRC2018",
        "path": "cmrc2018",
        "config": None,
        "description": "中文机器阅读理解数据集"
    },
    {
        "name": "DuReader-Triplet",
        "path": "sentence-transformers/dureader",
        "config": "triplet",
        "description": "DuReader 三元组数据集 (query-positive-negative)"
    },
    {
        "name": "T2Ranking",
        "path": "THUIR/T2Ranking",
        "config": None,
        "description": "中文段落排序数据集"
    },
]


def download_dataset(ds_info):
    """下载单个数据集"""
    print(f"\n下载: {ds_info['name']}")
    print(f"描述: {ds_info['description']}")
    
    save_path = DATA_DIR / ds_info['name'].replace(" ", "_")
    
    if save_path.exists() and any(save_path.iterdir()):
        print(f"✓ 数据集已存在: {save_path}")
        return True
    
    try:
        # 加载数据集
        config = ds_info.get("config")
        if config:
            dataset = load_dataset(ds_info['path'], config)
        else:
            dataset = load_dataset(ds_info['path'])
        
        # 保存到本地
        dataset.save_to_disk(str(save_path))
        print(f"✓ 下载完成: {save_path}")
        return True
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print(f"  可以稍后手动下载: {ds_info['path']}")
        return False


def main():
    """主函数"""
    
    print("\n开始下载数据集...")
    print("-" * 60)
    
    success_count = 0
    
    for ds_info in DATASETS:
        if download_dataset(ds_info):
            success_count += 1
    
    print("\n" + "=" * 60)
    print("数据集下载完成!")
    print("=" * 60)
    print(f"成功: {success_count}/{len(DATASETS)}")
    print()
    
    # 显示已下载的数据集
    print("已下载的数据集:")
    for item in DATA_DIR.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            # 计算大小
            total_size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
            size_mb = total_size / (1024**2)
            print(f"  ✓ {item.name} ({size_mb:.2f} MB)")
    
    print()


if __name__ == "__main__":
    main()

