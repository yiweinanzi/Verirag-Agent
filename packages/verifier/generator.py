"""
可验证生成器
实现 best-of-N with verification 策略
"""

from typing import List, Dict, Any, Optional, Callable
from loguru import logger

from .verifier import StepVerifier, ClaimExtractor


def verified_generate(
    prompt: str,
    retriever: Any,
    generator: Callable,
    verifier: StepVerifier,
    recipe: Dict[str, Any],
    max_iterations: int = 2,
) -> Dict[str, Any]:
    """
    可验证生成
    
    策略:
    1. 生成 N 个候选答案
    2. 用 Verifier 评分
    3. 选择最优答案
    4. 如果分数低于阈值，回溯并重试
    
    Args:
        prompt: 提示词
        retriever: 检索器
        generator: 生成函数
        verifier: 验证器
        recipe: 检索配方
        max_iterations: 最大迭代次数
        
    Returns:
        最终结果字典
    """
    candidate_n = recipe.get("candidate_n", 3)
    min_score = recipe.get("min_verifier_score", 0.62)
    
    best_result = None
    best_score = 0.0
    
    for iteration in range(max_iterations):
        logger.info(f"Verification iteration {iteration + 1}/{max_iterations}")
        
        # 1. 生成候选答案
        candidates = []
        for i in range(candidate_n):
            try:
                # 调用生成器
                answer = generator(prompt)
                candidates.append(answer)
                logger.debug(f"Generated candidate {i + 1}/{candidate_n}")
            except Exception as e:
                logger.error(f"Failed to generate candidate {i + 1}: {e}")
        
        if not candidates:
            logger.error("No candidates generated")
            break
        
        # 2. 获取证据
        # 这里假设 retriever 已经在 prompt 中提供了证据
        # 实际实现中可能需要重新检索
        evidence_list = recipe.get("evidence", [])
        
        # 3. 验证每个候选
        scored_candidates = []
        for candidate in candidates:
            score, claims = verifier.score_chain(candidate, evidence_list)
            scored_candidates.append({
                "answer": candidate,
                "score": score,
                "claims": claims,
            })
            logger.debug(f"Candidate score: {score:.3f}")
        
        # 4. 选择最优候选
        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        current_best = scored_candidates[0]
        
        if current_best["score"] > best_score:
            best_result = current_best
            best_score = current_best["score"]
        
        # 5. 检查是否满足阈值
        if best_score >= min_score:
            logger.info(f"Found satisfactory answer with score {best_score:.3f}")
            break
        
        # 6. 回溯：尝试刷新证据
        if iteration < max_iterations - 1:
            logger.info(f"Score {best_score:.3f} below threshold {min_score}, retrying...")
            # 这里可以实现更复杂的回溯策略
            # 例如：重新检索、调整检索参数等
            pass
    
    # 构建最终结果
    if best_result is None:
        logger.warning("No valid result generated, returning fallback")
        return {
            "answer": "抱歉，我无法生成满足质量要求的答案。",
            "score": 0.0,
            "claims": [],
            "verified": False,
        }
    
    result = {
        "answer": best_result["answer"],
        "score": best_score,
        "claims": [claim.to_dict() for claim in best_result["claims"]],
        "verified": best_score >= min_score,
        "iterations": iteration + 1,
    }
    
    logger.info(f"Final result score: {best_score:.3f}, verified: {result['verified']}")
    
    return result


def refresh_citations(
    prompt: str,
    retriever: Any,
    recipe: Dict[str, Any],
) -> str:
    """
    刷新引用证据
    
    当验证失败时，尝试获取新的证据
    
    Args:
        prompt: 原始提示词
        retriever: 检索器
        recipe: 检索配方
        
    Returns:
        更新后的提示词
    """
    # 从 prompt 中提取查询
    # 简化实现：假设 prompt 包含查询
    query = recipe.get("query", "")
    
    if not query:
        logger.warning("No query found in recipe, cannot refresh citations")
        return prompt
    
    # 重新检索
    try:
        new_evidence = retriever.retrieve(query, recipe)
        
        # 更新 recipe 中的证据
        recipe["evidence"] = [
            {
                "text": e.text,
                "source": e.source,
                "score": e.score,
            }
            for e in new_evidence
        ]
        
        # 重新构建 prompt
        # 这里需要根据实际的 prompt 模板来实现
        logger.info(f"Refreshed {len(new_evidence)} citations")
        
    except Exception as e:
        logger.error(f"Failed to refresh citations: {e}")
    
    return prompt


def select_best(
    scored_candidates: List[tuple],
    min_score: float,
) -> Optional[Any]:
    """
    选择最优候选
    
    Args:
        scored_candidates: (候选, 分数) 列表
        min_score: 最低分数阈值
        
    Returns:
        最优候选，如果没有满足阈值的则返回 None
    """
    if not scored_candidates:
        return None
    
    # 按分数排序
    scored_candidates.sort(key=lambda x: x[1], reverse=True)
    
    # 返回最优的且满足阈值的
    best_candidate, best_score = scored_candidates[0]
    
    if best_score >= min_score:
        return best_candidate
    else:
        return None


def fallback_refusal() -> Dict[str, Any]:
    """
    回退拒答
    
    当所有尝试都失败时返回
    """
    return {
        "answer": "抱歉，我无法基于现有证据生成可靠的答案。",
        "score": 0.0,
        "claims": [],
        "verified": False,
        "fallback": True,
    }

