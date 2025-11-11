"""
Verifier 实现
用于验证生成内容的事实一致性和证据支持度
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
import re


@dataclass
class Claim:
    """原子事实声明"""
    text: str
    supported: bool = False
    supporting_citations: List[str] = None
    confidence: float = 0.0
    
    def __post_init__(self):
        if self.supporting_citations is None:
            self.supporting_citations = []
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_text": self.text,
            "supported": self.supported,
            "supporting_citations": self.supporting_citations,
            "confidence": self.confidence,
        }


class ClaimExtractor:
    """原子事实提取器"""
    
    @staticmethod
    def extract(text: str) -> List[Claim]:
        """
        从文本中提取原子事实
        
        简化实现：按句子分割
        实际应该使用更复杂的 NLP 方法
        
        Args:
            text: 输入文本
            
        Returns:
            原子事实列表
        """
        # 按句子分割
        sentences = re.split(r'[。！？.!?]\s*', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        claims = [Claim(text=sent) for sent in sentences]
        
        logger.debug(f"Extracted {len(claims)} claims from text")
        
        return claims


class StepVerifier:
    """
    步骤验证器
    验证每个生成步骤/原子事实是否被证据支持
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化验证器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.min_score = self.config.get("min_score", 0.6)

        # 初始化模型状态
        self.model = None
        self.nli_tokenizer = None
        self.nli_model = None
        self.device = None

        # 可选：加载专门的验证模型
        # 这里使用简化的基于规则的方法
        self.use_model = self.config.get("use_model", False)

        if self.use_model:
            self._init_model()
    
    def _init_model(self):
        """初始化验证模型 (NLI)"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch

            # 使用中文 NLI 模型
            model_name = self.config.get("nli_model", "uer/roberta-base-chinese-extractive-qa")
            # 或者使用: "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

            logger.info(f"Loading NLI model: {model_name}")
            self.nli_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.nli_model.eval()

            # 设置设备
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.nli_model.to(self.device)

            logger.info(f"NLI model loaded on {self.device}")
            self.model = "nli"

        except Exception as e:
            logger.warning(f"Failed to load NLI model: {e}, using rule-based approach")
            self.model = None
    
    def score(
        self,
        claim: str,
        evidence_list: List[Dict[str, Any]],
    ) -> float:
        """
        评估单个声明的支持度

        Args:
            claim: 声明文本
            evidence_list: 证据列表

        Returns:
            支持度分数 [0, 1]
        """
        if not evidence_list:
            return 0.0

        # 如果有 NLI 模型,使用模型
        if self.model == "nli":
            return self._score_with_nli(claim, evidence_list)
        else:
            # 否则使用规则方法
            return self._score_with_rules(claim, evidence_list)

    def _score_with_nli(self, claim: str, evidence_list: List[Dict[str, Any]]) -> float:
        """使用 NLI 模型评分"""
        import torch

        scores = []
        for evidence in evidence_list:
            evidence_text = evidence.get("text", "")

            # NLI 输入: premise (证据) -> hypothesis (声明)
            inputs = self.nli_tokenizer(
                evidence_text,
                claim,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.nli_model(**inputs)
                logits = outputs.logits

                # 假设标签: 0=entailment, 1=neutral, 2=contradiction
                # 或者: 0=contradiction, 1=neutral, 2=entailment (取决于模型)
                probs = torch.softmax(logits, dim=-1)

                # 取 entailment 概率作为支持度
                # 这里假设 label 2 是 entailment,根据实际模型调整
                entailment_score = probs[0][2].item() if probs.shape[1] > 2 else probs[0][0].item()
                scores.append(entailment_score)

        return max(scores) if scores else 0.0

    def _score_with_rules(self, claim: str, evidence_list: List[Dict[str, Any]]) -> float:
        """使用规则方法评分"""
        max_score = 0.0

        for evidence in evidence_list:
            evidence_text = evidence.get("text", "")
            score = self._compute_overlap(claim, evidence_text)
            max_score = max(max_score, score)

        return max_score
    
    def _compute_overlap(self, claim: str, evidence: str) -> float:
        """
        计算文本重叠度
        
        简化实现：基于词汇重叠
        实际应该使用语义相似度模型
        """
        # 分词 (简化版)
        claim_words = set(claim.lower().split())
        evidence_words = set(evidence.lower().split())
        
        if not claim_words:
            return 0.0
        
        # Jaccard 相似度
        intersection = claim_words & evidence_words
        union = claim_words | evidence_words
        
        if not union:
            return 0.0
        
        jaccard = len(intersection) / len(union)
        
        # 也考虑包含关系
        containment = len(intersection) / len(claim_words)
        
        # 综合分数
        score = 0.6 * jaccard + 0.4 * containment
        
        return score
    
    def verify_claims(
        self,
        claims: List[Claim],
        evidence_list: List[Dict[str, Any]],
    ) -> Tuple[List[Claim], float]:
        """
        验证所有声明
        
        Args:
            claims: 声明列表
            evidence_list: 证据列表
            
        Returns:
            (验证后的声明列表, 总体分数)
        """
        verified_claims = []
        total_score = 0.0
        
        for claim in claims:
            # 计算支持度
            score = self.score(claim.text, evidence_list)
            
            # 更新声明
            claim.confidence = score
            claim.supported = score >= self.min_score
            
            # 找到支持的证据
            if claim.supported:
                claim.supporting_citations = self._find_supporting_evidence(
                    claim.text, evidence_list
                )
            
            verified_claims.append(claim)
            total_score += score
        
        # 计算平均分数
        avg_score = total_score / len(claims) if claims else 0.0
        
        logger.debug(f"Verified {len(claims)} claims, avg score: {avg_score:.3f}")
        
        return verified_claims, avg_score
    
    def _find_supporting_evidence(
        self,
        claim: str,
        evidence_list: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[str]:
        """
        找到支持该声明的证据
        
        Args:
            claim: 声明文本
            evidence_list: 证据列表
            top_k: 返回前 k 个证据
            
        Returns:
            证据 ID 列表
        """
        # 计算每个证据的分数
        scored_evidence = []
        for evidence in evidence_list:
            score = self._compute_overlap(claim, evidence.get("text", ""))
            if score >= self.min_score:
                scored_evidence.append((evidence.get("source", "unknown"), score))
        
        # 排序并返回 top-k
        scored_evidence.sort(key=lambda x: x[1], reverse=True)
        
        return [source for source, _ in scored_evidence[:top_k]]
    
    def score_chain(
        self,
        answer: str,
        evidence_list: List[Dict[str, Any]],
    ) -> Tuple[float, List[Claim]]:
        """
        评估整个答案链
        
        Args:
            answer: 答案文本
            evidence_list: 证据列表
            
        Returns:
            (总体分数, 验证后的声明列表)
        """
        # 提取声明
        claims = ClaimExtractor.extract(answer)
        
        # 验证声明
        verified_claims, avg_score = self.verify_claims(claims, evidence_list)
        
        return avg_score, verified_claims


class ProcessRewardModel:
    """
    过程奖励模型 (PRM)
    预测每一步推理的质量
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 PRM
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # TODO: 加载训练好的 PRM 模型
        logger.info("PRM not implemented, using StepVerifier as fallback")
        self.verifier = StepVerifier(config)
    
    def score_step(
        self,
        step: str,
        context: str,
        evidence_list: List[Dict[str, Any]],
    ) -> float:
        """
        评估单步推理的质量
        
        Args:
            step: 当前步骤文本
            context: 上下文
            evidence_list: 证据列表
            
        Returns:
            质量分数 [0, 1]
        """
        # 使用 Verifier 作为简化实现
        score = self.verifier.score(step, evidence_list)
        
        return score
    
    def score_trajectory(
        self,
        steps: List[str],
        evidence_list: List[Dict[str, Any]],
    ) -> List[float]:
        """
        评估整个推理轨迹
        
        Args:
            steps: 推理步骤列表
            evidence_list: 证据列表
            
        Returns:
            每步的分数列表
        """
        scores = []
        context = ""
        
        for step in steps:
            score = self.score_step(step, context, evidence_list)
            scores.append(score)
            context += step + " "
        
        return scores

