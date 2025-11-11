"""
VeriRAG 检索器模块
包含 Dense、Graph、Structured 三种检索器及其融合逻辑
"""

from .base import BaseRetriever, RetrievalResult
from .dense import DenseRetriever
from .graph import GraphRetriever
from .structured import StructuredRetriever
from .mix import HybridRetriever, normalize_scores, fuse_results

__all__ = [
    "BaseRetriever",
    "RetrievalResult",
    "DenseRetriever",
    "GraphRetriever",
    "StructuredRetriever",
    "HybridRetriever",
    "normalize_scores",
    "fuse_results",
]

