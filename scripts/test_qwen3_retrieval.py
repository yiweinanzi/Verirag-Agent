#!/usr/bin/env python3
"""
测试 Qwen3 模型的检索功能
"""

import os
import sys
from pathlib import Path
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from loguru import logger

# 设置离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'


def test_qwen3_retrieval():
    """测试 Qwen3 检索"""
    logger.info("=" * 60)
    logger.info("测试 Qwen3-Embedding-8B 检索")
    logger.info("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        
        # 加载模型
        model_path = "models/Qwen3-Embedding-8B"
        logger.info(f"加载嵌入模型: {model_path}")
        model = SentenceTransformer(model_path, device='cuda' if os.path.exists('/dev/nvidia0') else 'cpu')
        
        # 加载索引
        index_path = "data/processed/qwen3_index/faiss_index.bin"
        logger.info(f"加载 FAISS 索引: {index_path}")
        index = faiss.read_index(index_path)
        
        # 加载文档
        docs_path = "data/processed/qwen3_index/documents.json"
        with open(docs_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        logger.info(f"索引包含 {index.ntotal} 个向量")
        logger.info(f"向量维度: {index.d}")
        logger.info(f"文档数: {len(documents)}")
        
        # 测试查询
        queries = [
            "GraphRAG 是什么?",
            "如何选择嵌入模型?",
            "ColBERT 的优势是什么?",
            "Qwen3 模型的特点",
            "混合检索系统的性能对比",
        ]
        
        for query in queries:
            logger.info(f"\n查询: {query}")
            
            # 生成查询向量
            query_vec = model.encode([query], normalize_embeddings=True)
            
            # 检索
            k = 3
            scores, indices = index.search(query_vec.astype('float32'), k)
            
            logger.info(f"Top-{k} 结果:")
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                doc = documents[idx]
                text_preview = doc['text'][:80] + "..." if len(doc['text']) > 80 else doc['text']
                logger.info(f"  {i+1}. [分数: {score:.4f}] {doc['source']} - {text_preview}")
        
        logger.info("\n✅ Qwen3 检索测试通过!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Qwen3 检索测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def compare_with_bge():
    """对比 Qwen3 和 BGE 的检索效果"""
    logger.info("\n" + "=" * 60)
    logger.info("对比 Qwen3 vs BGE 检索效果")
    logger.info("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        
        # 加载两个模型
        logger.info("加载模型...")
        qwen3_model = SentenceTransformer("models/Qwen3-Embedding-8B", device='cuda' if os.path.exists('/dev/nvidia0') else 'cpu')
        bge_model = SentenceTransformer("models/bge-base-zh-v1.5", device='cuda' if os.path.exists('/dev/nvidia0') else 'cpu')
        
        # 加载索引
        qwen3_index = faiss.read_index("data/processed/qwen3_index/faiss_index.bin")
        bge_index = faiss.read_index("data/processed/dense_index/faiss_index.bin")
        
        # 加载文档
        with open("data/processed/qwen3_index/documents.json", 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        # 测试查询
        query = "GraphRAG 的核心技术是什么?"
        logger.info(f"\n测试查询: {query}")
        
        # Qwen3 检索
        logger.info("\n【Qwen3-Embedding-8B 结果】")
        qwen3_vec = qwen3_model.encode([query], normalize_embeddings=True)
        scores, indices = qwen3_index.search(qwen3_vec.astype('float32'), 3)
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            doc = documents[idx]
            text_preview = doc['text'][:60] + "..."
            logger.info(f"  {i+1}. [分数: {score:.4f}] {text_preview}")
        
        # BGE 检索
        logger.info("\n【BGE-Base-ZH-v1.5 结果】")
        bge_vec = bge_model.encode([query], normalize_embeddings=True)
        scores, indices = bge_index.search(bge_vec.astype('float32'), 3)
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            doc = documents[idx]
            text_preview = doc['text'][:60] + "..."
            logger.info(f"  {i+1}. [分数: {score:.4f}] {text_preview}")
        
        logger.info("\n✅ 对比测试完成!")
        return True
        
    except Exception as e:
        logger.error(f"❌ 对比测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    logger.info("VeriRAG Qwen3 检索功能测试")
    logger.info("=" * 60)
    
    results = []
    
    # 测试 Qwen3 检索
    results.append(("Qwen3 检索", test_qwen3_retrieval()))
    
    # 对比测试
    results.append(("Qwen3 vs BGE 对比", compare_with_bge()))
    
    # 总结
    logger.info("\n" + "=" * 60)
    logger.info("测试总结")
    logger.info("=" * 60)
    
    for name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        logger.info(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        logger.info("\n🎉 所有测试通过!")
    else:
        logger.info("\n⚠️ 部分测试失败")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

