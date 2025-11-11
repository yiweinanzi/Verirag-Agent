#!/usr/bin/env python3
"""
测试检索功能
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


def test_dense_retrieval():
    """测试 Dense 检索"""
    logger.info("=" * 60)
    logger.info("测试 Dense 检索")
    logger.info("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        
        # 加载模型
        model_path = "models/bge-base-zh-v1.5"
        logger.info(f"加载嵌入模型: {model_path}")
        model = SentenceTransformer(model_path)
        
        # 加载索引
        index_path = "data/processed/dense_index/faiss_index.bin"
        logger.info(f"加载 FAISS 索引: {index_path}")
        index = faiss.read_index(index_path)
        
        # 加载文档
        docs_path = "data/processed/dense_index/documents.json"
        with open(docs_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        logger.info(f"索引包含 {index.ntotal} 个向量")
        logger.info(f"文档数: {len(documents)}")
        
        # 测试查询
        queries = [
            "GraphRAG 是什么?",
            "如何选择嵌入模型?",
            "ColBERT 的优势是什么?",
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
                text_preview = doc['text'][:100] + "..." if len(doc['text']) > 100 else doc['text']
                logger.info(f"  {i+1}. [分数: {score:.4f}] {doc['source']} - {text_preview}")
        
        logger.info("\n✅ Dense 检索测试通过!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Dense 检索测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_graph_retrieval():
    """测试 Graph 检索"""
    logger.info("\n" + "=" * 60)
    logger.info("测试 Graph 检索")
    logger.info("=" * 60)
    
    try:
        # 加载知识图谱
        graph_path = "data/processed/graphrag/knowledge_graph.json"
        logger.info(f"加载知识图谱: {graph_path}")
        with open(graph_path, 'r', encoding='utf-8') as f:
            graph = json.load(f)
        
        # 加载社区
        communities_path = "data/processed/graphrag/communities.json"
        with open(communities_path, 'r', encoding='utf-8') as f:
            communities = json.load(f)
        
        # 加载摘要
        summaries_path = "data/processed/graphrag/community_summaries.json"
        with open(summaries_path, 'r', encoding='utf-8') as f:
            summaries = json.load(f)
        
        logger.info(f"实体数: {len(graph['entities'])}")
        logger.info(f"关系数: {len(graph['relationships'])}")
        logger.info(f"社区数: {len(communities)}")
        
        # 显示一些实体
        logger.info("\n示例实体:")
        for entity in graph['entities'][:5]:
            logger.info(f"  - {entity['name']} ({entity['type']}) - 出现在 {entity['count']} 个文档")
        
        # 显示社区摘要
        logger.info("\n社区摘要:")
        for summary in summaries[:3]:
            logger.info(f"  - {summary['community_id']}: {summary['summary']}")
        
        # 简单的实体检索测试
        query = "GraphRAG"
        logger.info(f"\n查询实体: {query}")
        
        matching_entities = [e for e in graph['entities'] if query.lower() in e['name'].lower()]
        logger.info(f"找到 {len(matching_entities)} 个匹配实体:")
        for entity in matching_entities[:3]:
            logger.info(f"  - {entity['name']} - 文档: {entity['documents']}")
        
        logger.info("\n✅ Graph 检索测试通过!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Graph 检索测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    logger.info("VeriRAG 检索功能测试")
    logger.info("=" * 60)
    
    results = []
    
    # 测试 Dense 检索
    results.append(("Dense 检索", test_dense_retrieval()))
    
    # 测试 Graph 检索
    results.append(("Graph 检索", test_graph_retrieval()))
    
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

