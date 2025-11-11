"""
QAFactEval 评测器
基于 QA 的事实一致性评估
"""

from typing import List, Dict, Any, Optional
from loguru import logger


class QAFactEvalEvaluator:
    """
    QAFactEval 评测器
    
    QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization
    论文: https://arxiv.org/abs/2112.08542
    GitHub: https://github.com/salesforce/QAFactEval
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化评测器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.available = self._init_qafacteval()
    
    def _init_qafacteval(self) -> bool:
        """初始化 QAFactEval"""
        try:
            from qafacteval import QAFactEval as QAFactEvalModel
            
            # 初始化模型
            use_gpu = self.config.get("use_gpu", True)
            model_name = self.config.get("model_name", "default")
            
            self.model = QAFactEvalModel(
                cuda_device=0 if use_gpu else -1,
                use_lerc_quip=True,  # 使用 LERC-QUIP 模型
                verbose=False,
            )
            
            logger.info("QAFactEval initialized successfully")
            return True
            
        except ImportError:
            logger.warning(
                "QAFactEval not installed. Install with: "
                "pip install git+https://github.com/salesforce/QAFactEval.git"
            )
            self.model = None
            return False
        except Exception as e:
            logger.error(f"Failed to initialize QAFactEval: {e}")
            self.model = None
            return False
    
    def evaluate_single(
        self,
        source: str,
        summary: str,
        return_qa_pairs: bool = False,
    ) -> Dict[str, Any]:
        """
        评估单个样本
        
        Args:
            source: 源文本 (证据)
            summary: 摘要/生成文本
            return_qa_pairs: 是否返回 QA 对
            
        Returns:
            评测结果字典
        """
        if not self.available:
            logger.warning("QAFactEval not available")
            return {"error": "QAFactEval not available"}
        
        try:
            # 调用 QAFactEval
            results = self.model.score_batch_qafacteval(
                sources=[source],
                summaries=[summary],
                return_qa_pairs=return_qa_pairs,
            )
            
            # 提取结果
            result = {
                "qafacteval_score": results[0]["qa-eval"]["lerc_quip"],
                "num_qa_pairs": len(results[0].get("qa-pairs", [])),
            }
            
            if return_qa_pairs:
                result["qa_pairs"] = results[0].get("qa-pairs", [])
            
            logger.info(f"QAFactEval score: {result['qafacteval_score']:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"QAFactEval evaluation failed: {e}")
            return {"error": str(e)}
    
    def evaluate_batch(
        self,
        sources: List[str],
        summaries: List[str],
        return_qa_pairs: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        批量评估
        
        Args:
            sources: 源文本列表
            summaries: 摘要列表
            return_qa_pairs: 是否返回 QA 对
            
        Returns:
            评测结果列表
        """
        if not self.available:
            logger.warning("QAFactEval not available")
            return [{"error": "QAFactEval not available"}] * len(sources)
        
        try:
            # 批量调用
            results = self.model.score_batch_qafacteval(
                sources=sources,
                summaries=summaries,
                return_qa_pairs=return_qa_pairs,
            )
            
            # 构建结果
            output = []
            for res in results:
                result = {
                    "qafacteval_score": res["qa-eval"]["lerc_quip"],
                    "num_qa_pairs": len(res.get("qa-pairs", [])),
                }
                
                if return_qa_pairs:
                    result["qa_pairs"] = res.get("qa-pairs", [])
                
                output.append(result)
            
            logger.info(f"QAFactEval batch evaluation completed: {len(output)} samples")
            
            return output
            
        except Exception as e:
            logger.error(f"QAFactEval batch evaluation failed: {e}")
            return [{"error": str(e)}] * len(sources)
    
    def evaluate_with_context(
        self,
        question: str,
        answer: str,
        contexts: List[str],
    ) -> Dict[str, Any]:
        """
        评估 RAG 场景 (问题-答案-上下文)
        
        Args:
            question: 问题
            answer: 答案
            contexts: 上下文列表
            
        Returns:
            评测结果
        """
        # 将上下文拼接为源文本
        source = "\n\n".join(contexts)
        
        # 将问题和答案组合
        summary = f"Q: {question}\nA: {answer}"
        
        return self.evaluate_single(source, summary)

