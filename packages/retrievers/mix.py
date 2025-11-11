"""
三重检索融合 (MoE-Retriever)
融合 Dense、Graph、Structured 三种检索器的结果
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from loguru import logger
from collections import defaultdict

from .base import BaseRetriever, RetrievalResult, RetrieverType
from .dense import DenseRetriever
from .graph import GraphRetriever
from .structured import StructuredRetriever


def normalize_scores(
    results: List[RetrievalResult],
    method: str = "min-max"
) -> List[RetrievalResult]:
    """
    归一化检索分数
    
    Args:
        results: 检索结果列表
        method: 归一化方法 ("min-max" 或 "z-score")
        
    Returns:
        归一化后的结果列表
    """
    if not results:
        return results
    
    scores = np.array([r.score for r in results])
    
    if method == "min-max":
        # Min-Max 归一化到 [0, 1]
        min_score = scores.min()
        max_score = scores.max()
        if max_score - min_score > 0:
            normalized = (scores - min_score) / (max_score - min_score)
        else:
            normalized = np.ones_like(scores)
    
    elif method == "z-score":
        # Z-score 归一化
        mean = scores.mean()
        std = scores.std()
        if std > 0:
            normalized = (scores - mean) / std
            # 映射到 [0, 1]
            normalized = 1 / (1 + np.exp(-normalized))
        else:
            normalized = np.ones_like(scores)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    # 更新分数
    normalized_results = []
    for result, norm_score in zip(results, normalized):
        result.score = float(norm_score)
        normalized_results.append(result)
    
    return normalized_results


def fuse_results(
    results_list: List[List[RetrievalResult]],
    weights: Optional[List[float]] = None,
    dedup: bool = True,
) -> List[RetrievalResult]:
    """
    融合多个检索器的结果
    
    Args:
        results_list: 多个检索器的结果列表
        weights: 每个检索器的权重
        dedup: 是否去重
        
    Returns:
        融合后的结果列表
    """
    if not results_list:
        return []
    
    # 默认权重均等
    if weights is None:
        weights = [1.0 / len(results_list)] * len(results_list)
    
    # 归一化权重
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]
    
    # 收集所有结果
    all_results = defaultdict(lambda: {"result": None, "score": 0.0, "count": 0})
    
    for results, weight in zip(results_list, weights):
        for result in results:
            # 使用 source + text 的哈希作为唯一标识
            key = f"{result.source}::{result.text[:100]}"
            
            if all_results[key]["result"] is None:
                all_results[key]["result"] = result
            
            # 加权累加分数
            all_results[key]["score"] += result.score * weight
            all_results[key]["count"] += 1
    
    # 构建最终结果
    fused = []
    for key, data in all_results.items():
        result = data["result"]
        result.score = data["score"]
        
        # 添加融合元数据
        if result.metadata is None:
            result.metadata = {}
        result.metadata["fusion_count"] = data["count"]
        
        fused.append(result)
    
    # 按分数排序
    fused.sort(key=lambda x: x.score, reverse=True)
    
    return fused


class HybridRetriever:
    """
    混合检索器 (MoE-Retriever)
    融合 Dense、Graph、Structured 三种检索策略
    """
    
    def __init__(
        self,
        dense_config: Optional[Dict[str, Any]] = None,
        graph_config: Optional[Dict[str, Any]] = None,
        structured_config: Optional[Dict[str, Any]] = None,
        reranker_config: Optional[Dict[str, Any]] = None,
    ):
        """
        初始化混合检索器
        
        Args:
            dense_config: Dense 检索器配置
            graph_config: Graph 检索器配置
            structured_config: Structured 检索器配置
            reranker_config: Reranker 配置
        """
        self.retrievers = {}
        
        # 初始化各检索器
        if dense_config and dense_config.get("topk", 0) > 0:
            self.retrievers["dense"] = DenseRetriever(dense_config)
            logger.info("Dense retriever initialized")
        
        if graph_config and graph_config.get("enabled", False):
            self.retrievers["graph"] = GraphRetriever(graph_config)
            logger.info("Graph retriever initialized")
        
        if structured_config and structured_config.get("engine"):
            self.retrievers["structured"] = StructuredRetriever(structured_config)
            logger.info("Structured retriever initialized")
        
        # 初始化 Reranker (可选)
        self.reranker = None
        if reranker_config and reranker_config.get("enabled", False):
            self._init_reranker(reranker_config)
    
    def _init_reranker(self, config: Dict[str, Any]):
        """初始化 Reranker"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch
            
            model_name = config.get("model", "BAAI/bge-reranker-v2-m3")
            logger.info(f"Loading reranker: {model_name}")
            
            self.reranker_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.reranker_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.reranker_topk = config.get("topk", 10)
            
            logger.info("Reranker initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize reranker: {e}")
            self.reranker = None
    
    def retrieve(
        self,
        query: str,
        recipe: Dict[str, Any],
    ) -> List[RetrievalResult]:
        """
        执行混合检索
        
        Args:
            query: 查询文本
            recipe: 检索配方，包含各检索器的 k 和权重
                {
                    "k_dense": 8,
                    "k_graph": 6,
                    "k_struct": 8,
                    "alphas": [0.4, 0.35, 0.25]
                }
        
        Returns:
            融合后的检索结果
        """
        results_list = []
        weights = []
        
        # Dense 检索
        if "dense" in self.retrievers and recipe.get("k_dense", 0) > 0:
            dense_results = self.retrievers["dense"].search(query, recipe["k_dense"])
            dense_results = normalize_scores(dense_results, method="min-max")
            results_list.append(dense_results)
            weights.append(recipe["alphas"][0])
            logger.debug(f"Dense retrieved {len(dense_results)} results")
        
        # Graph 检索
        if "graph" in self.retrievers and recipe.get("k_graph", 0) > 0:
            graph_results = self.retrievers["graph"].search(query, recipe["k_graph"])
            graph_results = normalize_scores(graph_results, method="min-max")
            results_list.append(graph_results)
            weights.append(recipe["alphas"][1])
            logger.debug(f"Graph retrieved {len(graph_results)} results")
        
        # Structured 检索
        if "structured" in self.retrievers and recipe.get("k_struct", 0) > 0:
            struct_results = self.retrievers["structured"].search(query, recipe["k_struct"])
            struct_results = normalize_scores(struct_results, method="min-max")
            results_list.append(struct_results)
            weights.append(recipe["alphas"][2])
            logger.debug(f"Structured retrieved {len(struct_results)} results")
        
        # 融合结果
        fused_results = fuse_results(results_list, weights=weights, dedup=True)
        
        # Rerank (可选)
        if self.reranker and len(fused_results) > 0:
            fused_results = self._rerank(query, fused_results)
        
        return fused_results
    
    def _rerank(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """使用 Reranker 重排序"""
        import torch
        
        # 准备输入
        pairs = [[query, r.text] for r in results]
        
        # 编码
        with torch.no_grad():
            inputs = self.reranker_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            scores = self.reranker_model(**inputs, return_dict=True).logits.view(-1).float()
        
        # 更新分数
        for result, score in zip(results, scores):
            result.score = float(score)
            if result.metadata is None:
                result.metadata = {}
            result.metadata["reranked"] = True
        
        # 重新排序
        results.sort(key=lambda x: x.score, reverse=True)
        
        # 截断
        return results[:self.reranker_topk]
    
    def index(self, documents: List[Dict[str, Any]]) -> None:
        """索引文档到所有检索器"""
        for name, retriever in self.retrievers.items():
            logger.info(f"Indexing to {name} retriever")
            retriever.index(documents)

