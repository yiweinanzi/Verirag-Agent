"""
检索器基类定义
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from enum import Enum


class RetrieverType(str, Enum):
    """检索器类型枚举"""
    DENSE = "dense"
    GRAPH = "graph"
    STRUCTURED = "structured"


@dataclass
class RetrievalResult:
    """检索结果数据类"""
    text: str
    source: str
    score: float
    retriever_type: RetrieverType
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "text": self.text,
            "source": self.source,
            "score": self.score,
            "retriever_type": self.retriever_type.value,
            "metadata": self.metadata,
        }


class BaseRetriever(ABC):
    """检索器抽象基类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化检索器
        
        Args:
            config: 检索器配置字典
        """
        self.config = config
        self.retriever_type = self._get_retriever_type()
    
    @abstractmethod
    def _get_retriever_type(self) -> RetrieverType:
        """返回检索器类型"""
        pass
    
    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        执行检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            检索结果列表
        """
        pass
    
    @abstractmethod
    def index(self, documents: List[Dict[str, Any]]) -> None:
        """
        索引文档
        
        Args:
            documents: 文档列表，每个文档包含 text, source, metadata 等字段
        """
        pass
    
    def batch_search(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """
        批量检索
        
        Args:
            queries: 查询列表
            top_k: 每个查询返回的结果数量
            
        Returns:
            每个查询的检索结果列表
        """
        return [self.search(query, top_k) for query in queries]
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取检索器统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "retriever_type": self.retriever_type.value,
            "config": self.config,
        }

