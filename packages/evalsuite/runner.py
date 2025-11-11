"""
评测运行器
统一的评测执行接口
"""

from typing import List, Dict, Any
from pathlib import Path
import json
from loguru import logger

from .ragas_eval import RAGASEvaluator
from .citation_eval import CitationCoverageEvaluator


class EvalRunner:
    """评测运行器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化运行器
        
        Args:
            config: 评测配置
        """
        self.config = config
        
        # 初始化评测器
        self.ragas = RAGASEvaluator()
        self.citation = CitationCoverageEvaluator()
    
    def run_eval(
        self,
        dataset_name: str,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        运行评测
        
        Args:
            dataset_name: 数据集名称
            results: 系统输出结果列表
            
        Returns:
            评测结果
        """
        logger.info(f"Running evaluation on dataset: {dataset_name}")
        
        # 找到数据集配置
        dataset_config = None
        for ds in self.config.get("datasets", []):
            if ds["name"] == dataset_name:
                dataset_config = ds
                break
        
        if not dataset_config:
            logger.error(f"Dataset {dataset_name} not found in config")
            return {}
        
        metrics = dataset_config.get("metrics", [])
        
        eval_results = {
            "dataset": dataset_name,
            "total_samples": len(results),
            "metrics": {},
        }
        
        # 运行各项指标
        for metric in metrics:
            if metric.startswith("ragas."):
                # RAGAS 指标
                metric_name = metric.split(".")[-1]
                scores = self._eval_ragas(results, metric_name)
                eval_results["metrics"][metric] = scores
            
            elif metric == "citation_coverage":
                # 引用覆盖率
                scores = self._eval_citation_coverage(results)
                eval_results["metrics"][metric] = scores
            
            elif metric == "qafacteval":
                # QAFactEval
                logger.warning("QAFactEval not implemented yet")
            
            elif metric == "factscore":
                # FActScore
                logger.warning("FActScore not implemented yet")
        
        logger.info(f"Evaluation completed: {eval_results['metrics']}")
        
        return eval_results
    
    def _eval_ragas(
        self,
        results: List[Dict[str, Any]],
        metric_name: str,
    ) -> Dict[str, Any]:
        """评估 RAGAS 指标"""
        samples = []
        
        for result in results:
            sample = {
                "question": result.get("query", ""),
                "answer": result.get("answer", ""),
                "contexts": [e["text"] for e in result.get("evidence", [])],
            }
            
            if "ground_truth" in result:
                sample["ground_truth"] = result["ground_truth"]
            
            samples.append(sample)
        
        # 批量评估
        ragas_result = self.ragas.evaluate_batch(samples)
        
        return ragas_result
    
    def _eval_citation_coverage(
        self,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """评估引用覆盖率"""
        all_claims = []
        
        for result in results:
            claims = result.get("claims", [])
            all_claims.extend(claims)
        
        coverage_result = self.citation.evaluate_with_details(all_claims)
        
        return coverage_result
    
    def save_results(
        self,
        results: Dict[str, Any],
        output_path: str,
    ):
        """
        保存评测结果
        
        Args:
            results: 评测结果
            output_path: 输出路径
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_path}")

