#!/bin/bash
# 下载评测数据集脚本 (使用 HF Mirror)

set -e

# 使用 HF Mirror 加速下载
export HF_ENDPOINT=https://hf-mirror.com

DATA_DIR="${1:-data/datasets}"

echo "========================================="
echo "VeriRAG 数据集下载"
echo "========================================="
echo "数据目录: $DATA_DIR"
echo "使用镜像: $HF_ENDPOINT"
echo "========================================="

# 创建数据目录
mkdir -p "$DATA_DIR"

# 安装 datasets 库
if ! python -c "import datasets" &> /dev/null; then
    echo "安装 datasets 库..."
    pip install datasets
fi

# 下载数据集的 Python 脚本
cat > /tmp/download_datasets.py << 'EOF'
import os
from datasets import load_dataset

data_dir = os.environ.get("DATA_DIR", "data/datasets")

datasets_to_download = [
    # 中文 QA 数据集
    {
        "name": "CMRC2018",
        "path": "cmrc2018",
        "description": "中文机器阅读理解数据集"
    },
    {
        "name": "DuReader",
        "path": "PaddlePaddle/dureader_robust",
        "description": "百度阅读理解数据集"
    },
    # 英文 RAG 评测数据集
    {
        "name": "MS-MARCO",
        "path": "ms_marco",
        "config": "v2.1",
        "description": "微软机器阅读理解数据集"
    },
    {
        "name": "Natural Questions",
        "path": "natural_questions",
        "description": "Google 自然问题数据集"
    },
    # RAG 专用评测集
    {
        "name": "BEIR",
        "path": "BeIR/nfcorpus",
        "description": "信息检索评测基准"
    },
]

print("=" * 60)
print("开始下载数据集")
print("=" * 60)

for ds_info in datasets_to_download:
    print(f"\n下载: {ds_info['name']}")
    print(f"描述: {ds_info['description']}")
    
    try:
        save_path = os.path.join(data_dir, ds_info['name'].replace(" ", "_"))
        
        if os.path.exists(save_path):
            print(f"✓ 数据集已存在: {save_path}")
            continue
        
        # 加载数据集
        config = ds_info.get("config")
        if config:
            dataset = load_dataset(ds_info['path'], config)
        else:
            dataset = load_dataset(ds_info['path'])
        
        # 保存到本地
        dataset.save_to_disk(save_path)
        print(f"✓ 下载完成: {save_path}")
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print(f"  可以稍后手动下载: {ds_info['path']}")

print("\n" + "=" * 60)
print("数据集下载完成!")
print("=" * 60)
EOF

# 运行 Python 脚本
export DATA_DIR="$DATA_DIR"
python /tmp/download_datasets.py

# 清理临时文件
rm /tmp/download_datasets.py

echo ""
echo "========================================="
echo "下载完成!"
echo "========================================="
echo ""
echo "已下载的数据集:"
ls -lh "$DATA_DIR"
echo ""

