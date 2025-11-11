"""
引用覆盖率评测
评估答案中的声明被证据支持的比例
"""

from typing import List, Dict, Any
from loguru import logger


class CitationCoverageEvaluator:
    """引用覆盖率评测器"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化评测器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
    
    def evaluate(
        self,
        claims: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        评估引用覆盖率
        
        Args:
            claims: 声明列表，每个声明包含 supported 和 supporting_citations
            
        Returns:
            评测结果
        """
        if not claims:
            return {
                "coverage": 0.0,
                "total_claims": 0,
                "supported_claims": 0,
                "unsupported_claims": 0,
            }
        
        total = len(claims)
        supported = sum(1 for c in claims if c.get("supported", False))
        unsupported = total - supported
        
        coverage = supported / total if total > 0 else 0.0
        
        result = {
            "coverage": coverage,
            "total_claims": total,
            "supported_claims": supported,
            "unsupported_claims": unsupported,
        }
        
        logger.debug(f"Citation coverage: {coverage:.2%} ({supported}/{total})")
        
        return result
    
    def evaluate_with_details(
        self,
        claims: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        评估引用覆盖率（带详细信息）
        
        Args:
            claims: 声明列表
            
        Returns:
            详细评测结果
        """
        basic_result = self.evaluate(claims)
        
        # 添加详细信息
        unsupported_claims = [
            c["claim_text"] for c in claims if not c.get("supported", False)
        ]
        
        # 计算平均置信度
        confidences = [c.get("confidence", 0.0) for c in claims]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # 计算引用分布
        citation_counts = [len(c.get("supporting_citations", [])) for c in claims]
        avg_citations = sum(citation_counts) / len(citation_counts) if citation_counts else 0.0
        
        result = {
            **basic_result,
            "unsupported_claims": unsupported_claims,
            "avg_confidence": avg_confidence,
            "avg_citations_per_claim": avg_citations,
        }
        
        return result

