#!/usr/bin/env python3
"""
简化的索引构建脚本
构建 FAISS 向量索引用于测试
"""

import os
import sys
from pathlib import Path
import json
import pickle

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from loguru import logger


def load_documents(input_dir: str):
    """加载文档"""
    documents = []
    input_path = Path(input_dir)
    
    logger.info(f"从 {input_dir} 加载文档...")
    
    for file_path in input_path.glob("*.txt"):
        logger.info(f"读取文件: {file_path.name}")
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # 简单分块 (按段落)
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        
        for i, para in enumerate(paragraphs):
            if len(para) > 50:  # 过滤太短的段落
                documents.append({
                    "id": f"{file_path.stem}_{i}",
                    "text": para,
                    "source": file_path.name,
                    "chunk_id": i,
                })
    
    logger.info(f"加载了 {len(documents)} 个文档块")
    return documents


def build_embeddings(documents, model_name="BAAI/bge-base-zh-v1.5"):
    """构建嵌入向量"""
    try:
        from sentence_transformers import SentenceTransformer

        logger.info(f"加载嵌入模型: {model_name}")
        model = SentenceTransformer(model_name, device='cuda' if os.path.exists('/dev/nvidia0') else 'cpu')
        
        texts = [doc["text"] for doc in documents]
        logger.info(f"生成 {len(texts)} 个嵌入向量...")
        
        embeddings = model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True,
        )
        
        logger.info(f"嵌入向量形状: {embeddings.shape}")
        return embeddings
        
    except Exception as e:
        logger.error(f"构建嵌入失败: {e}")
        raise


def build_faiss_index(embeddings):
    """构建 FAISS 索引"""
    try:
        import faiss
        
        dimension = embeddings.shape[1]
        logger.info(f"构建 FAISS 索引,维度: {dimension}")
        
        # 使用 IndexFlatIP (内积,适合归一化向量)
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings.astype('float32'))
        
        logger.info(f"索引包含 {index.ntotal} 个向量")
        return index
        
    except Exception as e:
        logger.error(f"构建 FAISS 索引失败: {e}")
        raise


def save_index(index, documents, output_dir):
    """保存索引和文档"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存 FAISS 索引
    index_file = output_path / "faiss_index.bin"
    logger.info(f"保存 FAISS 索引到: {index_file}")
    
    try:
        import faiss
        faiss.write_index(index, str(index_file))
    except Exception as e:
        logger.error(f"保存 FAISS 索引失败: {e}")
        raise
    
    # 保存文档元数据
    docs_file = output_path / "documents.json"
    logger.info(f"保存文档元数据到: {docs_file}")
    with open(docs_file, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    # 保存统计信息
    stats = {
        "num_documents": len(documents),
        "index_size": index.ntotal,
        "dimension": index.d,
    }
    stats_file = output_path / "stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    
    logger.info("索引保存完成!")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="构建简化的向量索引")
    parser.add_argument("--input", default="data/raw", help="输入目录")
    parser.add_argument("--output", default="data/processed/simple_index", help="输出目录")
    parser.add_argument("--model", default="BAAI/bge-base-zh-v1.5", help="嵌入模型")
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("VeriRAG 简化索引构建")
    logger.info("=" * 60)
    logger.info(f"输入目录: {args.input}")
    logger.info(f"输出目录: {args.output}")
    logger.info(f"嵌入模型: {args.model}")
    logger.info("=" * 60)
    
    # 1. 加载文档
    documents = load_documents(args.input)
    
    # 2. 构建嵌入
    embeddings = build_embeddings(documents, args.model)
    
    # 3. 构建索引
    index = build_faiss_index(embeddings)
    
    # 4. 保存
    save_index(index, documents, args.output)
    
    logger.info("=" * 60)
    logger.info("索引构建完成!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

