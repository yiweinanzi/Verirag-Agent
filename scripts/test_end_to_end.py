#!/usr/bin/env python3
"""
端到端测试: 检索 + Reranker + GraphRAG
"""

import os
import sys
from pathlib import Path
import json
from typing import List, Dict, Any

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from loguru import logger

# 设置离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'


def dense_retrieve(query: str, topk: int = 10) -> List[Dict[str, Any]]:
    """Dense 检索"""
    from sentence_transformers import SentenceTransformer
    import faiss
    
    # 加载模型和索引
    model = SentenceTransformer("models/Qwen3-Embedding-8B", device='cuda' if os.path.exists('/dev/nvidia0') else 'cpu')
    index = faiss.read_index("data/processed/qwen3_index/faiss_index.bin")
    
    with open("data/processed/qwen3_index/documents.json", 'r', encoding='utf-8') as f:
        documents = json.load(f)
    
    # 检索
    query_vec = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(query_vec.astype('float32'), topk)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        doc = documents[idx]
        results.append({
            "text": doc["text"],
            "source": doc["source"],
            "score": float(score),
            "method": "dense",
        })
    
    return results


def graph_retrieve(query: str, topk: int = 5) -> List[Dict[str, Any]]:
    """Graph 检索"""
    # 加载知识图谱
    with open("data/processed/graphrag/knowledge_graph.json", 'r', encoding='utf-8') as f:
        graph = json.load(f)
    
    with open("data/processed/graphrag/community_summaries.json", 'r', encoding='utf-8') as f:
        summaries = json.load(f)
    
    # 简单的关键词匹配
    query_lower = query.lower()
    results = []
    
    # 搜索实体
    for entity in graph['entities']:
        if query_lower in entity['name'].lower():
            results.append({
                "text": f"实体: {entity['name']} (类型: {entity['type']}, 出现在 {entity['count']} 个文档)",
                "source": "knowledge_graph",
                "score": 0.9,
                "method": "graph_entity",
            })
    
    # 搜索社区摘要
    for summary in summaries[:topk]:
        if any(query_lower in entity.lower() for entity in summary['entities']):
            results.append({
                "text": summary['summary'],
                "source": "community_summary",
                "score": 0.8,
                "method": "graph_community",
            })
    
    return results[:topk]


def rerank(query: str, documents: List[Dict[str, Any]], topk: int = 5) -> List[Dict[str, Any]]:
    """Reranker 重排序 - 使用 Qwen3-Reranker-8B"""
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        # 加载 Qwen3 Reranker 模型
        model_path = "models/Qwen3-Reranker-8B"
        logger.info(f"加载 Reranker: {model_path}")

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        # 设置 padding token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # 重排序 - 逐个处理以避免 padding 问题
        scores = []
        for doc in documents:
            text = doc["text"][:512]  # 限制长度
            inputs = tokenizer(query, text, return_tensors='pt', truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs, return_dict=True)
                # Qwen3 Reranker 输出 logits [batch_size, num_labels]
                # 取第一个类别的分数 (相关性分数)
                logits = outputs.logits.float().cpu()
                score = logits[0, 0].item() if logits.shape[-1] > 1 else logits[0].item()
                scores.append(score)

        # 更新分数并排序
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)

        documents.sort(key=lambda x: x["rerank_score"], reverse=True)

        return documents[:topk]

    except Exception as e:
        logger.warning(f"Reranker 失败,使用原始排序: {e}")
        import traceback
        traceback.print_exc()
        return documents[:topk]


def test_end_to_end():
    """端到端测试"""
    logger.info("=" * 80)
    logger.info("VeriRAG 端到端测试")
    logger.info("=" * 80)
    
    queries = [
        "GraphRAG 的核心技术是什么?",
        "如何选择合适的嵌入模型?",
        "混合检索系统的优势",
    ]
    
    for query in queries:
        logger.info(f"\n{'='*80}")
        logger.info(f"查询: {query}")
        logger.info(f"{'='*80}")
        
        # 1. Dense 检索
        logger.info("\n【步骤 1: Dense 检索】")
        dense_results = dense_retrieve(query, topk=8)
        logger.info(f"检索到 {len(dense_results)} 个结果")
        for i, doc in enumerate(dense_results[:3]):
            text_preview = doc['text'][:60] + "..."
            logger.info(f"  {i+1}. [分数: {doc['score']:.4f}] {text_preview}")
        
        # 2. Graph 检索
        logger.info("\n【步骤 2: Graph 检索】")
        graph_results = graph_retrieve(query, topk=5)
        logger.info(f"检索到 {len(graph_results)} 个结果")
        for i, doc in enumerate(graph_results):
            logger.info(f"  {i+1}. [{doc['method']}] {doc['text'][:80]}")
        
        # 3. 合并结果
        logger.info("\n【步骤 3: 合并结果】")
        all_results = dense_results + graph_results
        logger.info(f"合并后共 {len(all_results)} 个结果")
        
        # 4. Reranker 重排序
        logger.info("\n【步骤 4: Reranker 重排序】")
        final_results = rerank(query, all_results, topk=5)
        logger.info(f"最终 Top-5 结果:")
        for i, doc in enumerate(final_results):
            rerank_score = doc.get('rerank_score', doc['score'])
            text_preview = doc['text'][:80] + "..."
            logger.info(f"  {i+1}. [Rerank分数: {rerank_score:.4f}] [{doc['method']}] {text_preview}")
        
        logger.info("\n" + "="*80)


def main():
    """主函数"""
    try:
        test_end_to_end()
        logger.info("\n✅ 端到端测试完成!")
        return True
    except Exception as e:
        logger.error(f"\n❌ 端到端测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

