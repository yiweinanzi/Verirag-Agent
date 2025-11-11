"""
检索策略决策模块
实现 Self-RAG 风格的自反思 gating
"""

from typing import Dict, Any, Tuple, NamedTuple, Optional, List
from loguru import logger
import re


class RetrieveRecipe(NamedTuple):
    """检索配方"""
    need_search: bool           # 是否需要检索
    k_dense: int                # Dense 检索数量
    k_graph: int                # Graph 检索数量
    k_struct: int               # Structured 检索数量
    alphas: Tuple[float, float, float]  # 权重 (dense, graph, structured)
    need_verify: bool           # 是否需要验证
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "need_search": self.need_search,
            "k_dense": self.k_dense,
            "k_graph": self.k_graph,
            "k_struct": self.k_struct,
            "alphas": list(self.alphas),
            "need_verify": self.need_verify,
        }


class QueryFeatures:
    """查询特征提取"""
    
    @staticmethod
    def extract(query: str) -> Dict[str, Any]:
        """
        提取查询特征
        
        Args:
            query: 查询文本
            
        Returns:
            特征字典
        """
        features = {}
        
        # 基础特征
        features["length"] = len(query)
        features["word_count"] = len(query.split())
        
        # 是否包含问号
        features["has_question_mark"] = "?" in query or "？" in query
        
        # 是否包含特殊关键词
        features["has_comparison"] = any(kw in query.lower() for kw in [
            "比较", "对比", "区别", "compare", "difference", "vs"
        ])
        
        features["has_aggregation"] = any(kw in query.lower() for kw in [
            "总结", "汇总", "统计", "多少", "summarize", "how many", "count"
        ])
        
        features["has_temporal"] = any(kw in query.lower() for kw in [
            "时间", "日期", "年", "月", "日", "when", "time", "date"
        ])
        
        # 命名实体数量估计 (简化版)
        # 实际应该使用 NER 模型
        features["entity_count"] = len(re.findall(r'[A-Z][a-z]+|[\u4e00-\u9fa5]{2,}', query))
        
        # 是否包含精确匹配需求 (引号、编号等)
        features["needs_exact_match"] = bool(
            re.search(r'["\']|第\d+|编号|条款|article|section', query)
        )
        
        # 复杂度估计
        features["complexity"] = QueryFeatures._estimate_complexity(features)
        
        return features
    
    @staticmethod
    def _estimate_complexity(features: Dict[str, Any]) -> str:
        """
        估计查询复杂度
        
        Returns:
            "simple", "medium", "complex"
        """
        score = 0
        
        if features["word_count"] > 15:
            score += 2
        elif features["word_count"] > 8:
            score += 1
        
        if features["has_comparison"]:
            score += 2
        
        if features["has_aggregation"]:
            score += 2
        
        if features["entity_count"] > 3:
            score += 1
        
        if score >= 4:
            return "complex"
        elif score >= 2:
            return "medium"
        else:
            return "simple"


class HeuristicPolicy:
    """
    启发式策略
    基于规则的检索配方生成
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化策略
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.default_weights = config.get("default_weights", {
            "dense": 0.4,
            "graph": 0.35,
            "structured": 0.25,
        })
        self.max_ctx_tokens = config.get("max_ctx_tokens", 6000)
    
    def plan(self, query: str, features: Optional[Dict[str, Any]] = None) -> RetrieveRecipe:
        """
        生成检索配方
        
        Args:
            query: 查询文本
            features: 查询特征 (可选)
            
        Returns:
            检索配方
        """
        # 提取特征
        if features is None:
            features = QueryFeatures.extract(query)
        
        logger.debug(f"Query features: {features}")
        
        # 决策逻辑
        complexity = features["complexity"]
        
        # 1. 是否需要检索
        need_search = True  # 默认总是检索
        
        # 2. 确定各检索器的 k
        if complexity == "simple":
            k_dense = 5
            k_graph = 0
            k_struct = 3
        elif complexity == "medium":
            k_dense = 8
            k_graph = 4
            k_struct = 5
        else:  # complex
            k_dense = 10
            k_graph = 8
            k_struct = 8
        
        # 3. 调整权重
        alphas = list(self.default_weights.values())
        
        # 如果需要精确匹配，提高 structured 权重
        if features["needs_exact_match"]:
            alphas = [0.25, 0.25, 0.5]
            logger.debug("Boosting structured weight for exact match")
        
        # 如果是比较/聚合类问题，提高 graph 权重
        elif features["has_comparison"] or features["has_aggregation"]:
            alphas = [0.3, 0.5, 0.2]
            logger.debug("Boosting graph weight for comparison/aggregation")
        
        # 归一化权重
        total = sum(alphas)
        alphas = tuple(a / total for a in alphas)
        
        # 4. 是否需要验证
        need_verify = complexity in ["medium", "complex"]
        
        recipe = RetrieveRecipe(
            need_search=need_search,
            k_dense=k_dense,
            k_graph=k_graph,
            k_struct=k_struct,
            alphas=alphas,
            need_verify=need_verify,
        )
        
        logger.info(f"Generated recipe: {recipe.to_dict()}")
        
        return recipe


class ContextualBanditPolicy:
    """
    上下文 Bandit 策略
    使用 Thompson Sampling 或 UCB 进行在线学习
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化 Bandit 策略

        Args:
            config: 配置字典
        """
        self.config = config
        self.algorithm = config.get("bandit_algorithm", "thompson")  # thompson 或 ucb
        self.exploration_rate = config.get("exploration_rate", 0.1)

        # 动作空间: 不同的检索配方
        self.actions = self._define_actions()

        # 统计信息: {action_id: {"pulls": int, "rewards": List[float], "alpha": float, "beta": float}}
        self.stats = {i: {"pulls": 0, "rewards": [], "alpha": 1.0, "beta": 1.0} for i in range(len(self.actions))}

        logger.info(f"ContextualBandit initialized with {self.algorithm} algorithm, {len(self.actions)} actions")

    def _define_actions(self) -> List[Dict[str, Any]]:
        """定义动作空间 (不同的检索配方)"""
        return [
            # Action 0: Dense-heavy
            {"k_dense": 10, "k_graph": 0, "k_struct": 5, "alphas": [0.7, 0.0, 0.3], "need_verify": True},
            # Action 1: Graph-heavy
            {"k_dense": 5, "k_graph": 10, "k_struct": 3, "alphas": [0.2, 0.6, 0.2], "need_verify": True},
            # Action 2: Structured-heavy
            {"k_dense": 5, "k_graph": 0, "k_struct": 10, "alphas": [0.3, 0.0, 0.7], "need_verify": True},
            # Action 3: Balanced
            {"k_dense": 8, "k_graph": 6, "k_struct": 8, "alphas": [0.4, 0.35, 0.25], "need_verify": True},
            # Action 4: Light (fast)
            {"k_dense": 5, "k_graph": 0, "k_struct": 3, "alphas": [0.6, 0.0, 0.4], "need_verify": False},
        ]

    def plan(self, query: str, features: Optional[Dict[str, Any]] = None) -> RetrieveRecipe:
        """
        选择最优动作

        Args:
            query: 查询文本
            features: 查询特征

        Returns:
            检索配方
        """
        if features is None:
            features = QueryFeatures.extract(query)

        # 选择动作
        action_id = self._select_action(features)
        action = self.actions[action_id]

        logger.debug(f"Bandit selected action {action_id}: {action}")

        # 转换为 RetrieveRecipe
        recipe = RetrieveRecipe(
            need_search=True,
            k_dense=action["k_dense"],
            k_graph=action["k_graph"],
            k_struct=action["k_struct"],
            alphas=tuple(action["alphas"]),
            need_verify=action["need_verify"],
        )

        return recipe

    def _select_action(self, features: Dict[str, Any]) -> int:
        """
        选择动作

        Args:
            features: 上下文特征

        Returns:
            动作 ID
        """
        import random

        # Epsilon-greedy exploration
        if random.random() < self.exploration_rate:
            return random.randint(0, len(self.actions) - 1)

        # Exploitation
        if self.algorithm == "thompson":
            return self._thompson_sampling()
        elif self.algorithm == "ucb":
            return self._ucb_selection()
        else:
            # 默认选择平均奖励最高的
            return self._greedy_selection()

    def _thompson_sampling(self) -> int:
        """Thompson Sampling"""
        import random

        samples = []
        for i in range(len(self.actions)):
            alpha = self.stats[i]["alpha"]
            beta = self.stats[i]["beta"]
            # Beta 分布采样
            sample = random.betavariate(alpha, beta)
            samples.append(sample)

        return samples.index(max(samples))

    def _ucb_selection(self) -> int:
        """Upper Confidence Bound"""
        import math

        total_pulls = sum(s["pulls"] for s in self.stats.values())
        if total_pulls == 0:
            return 0

        ucb_scores = []
        for i in range(len(self.actions)):
            pulls = self.stats[i]["pulls"]
            if pulls == 0:
                ucb_scores.append(float('inf'))
            else:
                avg_reward = sum(self.stats[i]["rewards"]) / pulls
                exploration_bonus = math.sqrt(2 * math.log(total_pulls) / pulls)
                ucb_scores.append(avg_reward + exploration_bonus)

        return ucb_scores.index(max(ucb_scores))

    def _greedy_selection(self) -> int:
        """贪心选择"""
        avg_rewards = []
        for i in range(len(self.actions)):
            if self.stats[i]["pulls"] == 0:
                avg_rewards.append(0.0)
            else:
                avg_rewards.append(sum(self.stats[i]["rewards"]) / self.stats[i]["pulls"])

        return avg_rewards.index(max(avg_rewards))

    def update(self, action_id: int, reward: float):
        """
        更新统计信息

        Args:
            action_id: 动作 ID
            reward: 奖励值 (0-1)
        """
        self.stats[action_id]["pulls"] += 1
        self.stats[action_id]["rewards"].append(reward)

        # 更新 Beta 分布参数 (用于 Thompson Sampling)
        self.stats[action_id]["alpha"] += reward
        self.stats[action_id]["beta"] += (1 - reward)

        logger.debug(f"Updated action {action_id}: pulls={self.stats[action_id]['pulls']}, avg_reward={sum(self.stats[action_id]['rewards'])/self.stats[action_id]['pulls']:.3f}")


class SelfReflectiveGating:
    """
    自反思 Gating
    Self-RAG 风格的检索策略决策
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化 Gating

        Args:
            config: 配置字典
        """
        self.config = config
        self.enabled = config.get("enabled", True)
        self.policy_model = config.get("policy_model", "heuristic")

        # 初始化策略
        if self.policy_model == "heuristic":
            self.policy = HeuristicPolicy(config)
        elif self.policy_model == "bandit":
            self.policy = ContextualBanditPolicy(config)
            logger.info("Using Contextual Bandit policy")
        elif self.policy_model == "learned":
            # 兼容旧配置
            self.policy = ContextualBanditPolicy(config)
            logger.info("'learned' policy mapped to Contextual Bandit")
        else:
            raise ValueError(f"Unknown policy model: {self.policy_model}")

        logger.info(f"SelfReflectiveGating initialized with {self.policy_model} policy")
    
    def plan(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> RetrieveRecipe:
        """
        生成检索配方
        
        Args:
            query: 查询文本
            context: 上下文信息 (历史、缓存命中等)
            
        Returns:
            检索配方
        """
        if not self.enabled:
            # 如果未启用，返回默认配方
            return self._default_recipe()
        
        # 提取特征
        features = QueryFeatures.extract(query)
        
        # 如果有上下文，增强特征
        if context:
            features.update(self._extract_context_features(context))
        
        # 调用策略生成配方
        recipe = self.policy.plan(query, features)
        
        return recipe
    
    def _default_recipe(self) -> RetrieveRecipe:
        """返回默认配方"""
        return RetrieveRecipe(
            need_search=True,
            k_dense=8,
            k_graph=6,
            k_struct=8,
            alphas=(0.4, 0.35, 0.25),
            need_verify=True,
        )
    
    def _extract_context_features(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """从上下文提取特征"""
        features = {}

        # 历史失败模式
        if "history" in context:
            features["has_history"] = True
            features["history_length"] = len(context["history"])

        # 缓存命中
        if "cache_hit" in context:
            features["cache_hit"] = context["cache_hit"]

        return features

    def update_policy(self, recipe: RetrieveRecipe, reward: float):
        """
        更新策略 (仅对 Bandit 策略有效)

        Args:
            recipe: 使用的检索配方
            reward: 奖励值 (0-1, 例如 RAGAS 分数)
        """
        if isinstance(self.policy, ContextualBanditPolicy):
            # 找到对应的 action_id
            # 简化实现: 根据配方参数匹配
            for action_id, action in enumerate(self.policy.actions):
                if (action["k_dense"] == recipe.k_dense and
                    action["k_graph"] == recipe.k_graph and
                    action["k_struct"] == recipe.k_struct):
                    self.policy.update(action_id, reward)
                    logger.info(f"Updated bandit policy with reward {reward:.3f} for action {action_id}")
                    break
        else:
            logger.debug("Policy update only supported for Bandit policy")

