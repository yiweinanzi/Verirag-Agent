"""
FActScore 评测器
评估生成内容的事实准确性
"""

from typing import List, Dict, Any, Optional
from loguru import logger


class FActScoreEvaluator:
    """
    FActScore 评测器
    
    FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation
    论文: https://arxiv.org/abs/2305.14251
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化评测器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.available = self._init_factscore()
    
    def _init_factscore(self) -> bool:
        """初始化 FActScore"""
        try:
            from factscore.factscorer import FactScorer
            
            # 初始化 FactScorer
            # 需要指定数据目录和模型
            data_dir = self.config.get("data_dir", ".cache/factscore")
            model_name = self.config.get("model_name", "retrieval+ChatGPT")
            
            self.scorer = FactScorer(
                data_dir=data_dir,
                model_name=model_name,
            )
            
            logger.info("FActScore initialized successfully")
            return True
            
        except ImportError:
            logger.warning(
                "FActScore not installed. Install with: "
                "pip install git+https://github.com/shmsw25/FActScore.git"
            )
            self.scorer = None
            return False
        except Exception as e:
            logger.error(f"Failed to initialize FActScore: {e}")
            self.scorer = None
            return False
    
    def evaluate_single(
        self,
        topic: str,
        generation: str,
        knowledge_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        评估单个生成
        
        Args:
            topic: 主题/实体
            generation: 生成的文本
            knowledge_source: 知识来源 (可选)
            
        Returns:
            评测结果字典
        """
        if not self.available:
            logger.warning("FActScore not available")
            return {"error": "FActScore not available"}
        
        try:
            # 调用 FActScore
            score_dict = self.scorer.get_score(
                topics=[topic],
                generations=[generation],
                knowledge_source=knowledge_source,
            )
            
            # 提取结果
            result = {
                "factscore": score_dict["score"][0],
                "num_facts_total": score_dict["num_facts_total"][0],
                "num_facts_correct": score_dict["num_facts_correct"][0],
                "decisions": score_dict.get("decisions", [[]])[0],
            }
            
            logger.info(f"FActScore: {result['factscore']:.3f} ({result['num_facts_correct']}/{result['num_facts_total']})")
            
            return result
            
        except Exception as e:
            logger.error(f"FActScore evaluation failed: {e}")
            return {"error": str(e)}
    
    def evaluate_batch(
        self,
        topics: List[str],
        generations: List[str],
        knowledge_source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        批量评估
        
        Args:
            topics: 主题列表
            generations: 生成文本列表
            knowledge_source: 知识来源
            
        Returns:
            评测结果列表
        """
        if not self.available:
            logger.warning("FActScore not available")
            return [{"error": "FActScore not available"}] * len(topics)
        
        try:
            # 批量调用
            score_dict = self.scorer.get_score(
                topics=topics,
                generations=generations,
                knowledge_source=knowledge_source,
            )
            
            # 构建结果
            results = []
            for i in range(len(topics)):
                result = {
                    "factscore": score_dict["score"][i],
                    "num_facts_total": score_dict["num_facts_total"][i],
                    "num_facts_correct": score_dict["num_facts_correct"][i],
                    "decisions": score_dict.get("decisions", [[]])[i] if "decisions" in score_dict else [],
                }
                results.append(result)
            
            logger.info(f"FActScore batch evaluation completed: {len(results)} samples")
            
            return results
            
        except Exception as e:
            logger.error(f"FActScore batch evaluation failed: {e}")
            return [{"error": str(e)}] * len(topics)

