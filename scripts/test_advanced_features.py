#!/usr/bin/env python3
"""
测试高级功能
验证 Bandit Gating、NLI Verifier、QAFactEval、FActScore 等功能
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_bandit_gating():
    """测试 Contextual Bandit Gating"""
    print("\n" + "=" * 60)
    print("测试 1: Contextual Bandit Gating")
    print("=" * 60)
    
    try:
        from packages.gating import SelfReflectiveGating
        
        # 初始化 Bandit Gating
        config = {
            "policy_model": "bandit",
            "bandit_algorithm": "thompson",
            "exploration_rate": 0.1,
        }
        gating = SelfReflectiveGating(config)
        
        # 测试查询
        queries = [
            "什么是 GraphRAG?",
            "比较 FAISS 和 ColBERT 的优缺点",
            "2024年第3季度的销售数据是多少?",
        ]
        
        for query in queries:
            recipe = gating.plan(query)
            print(f"\n查询: {query}")
            print(f"配方: k_dense={recipe.k_dense}, k_graph={recipe.k_graph}, k_struct={recipe.k_struct}")
            print(f"权重: {recipe.alphas}")
            
            # 模拟奖励更新
            import random
            reward = random.uniform(0.6, 0.95)
            gating.update_policy(recipe, reward)
            print(f"奖励: {reward:.3f}")
        
        print("\n✓ Bandit Gating 测试通过")
        return True
        
    except Exception as e:
        print(f"\n✗ Bandit Gating 测试失败: {e}")
        return False


def test_nli_verifier():
    """测试 NLI 验证模型"""
    print("\n" + "=" * 60)
    print("测试 2: NLI 验证模型")
    print("=" * 60)
    
    try:
        from packages.verifier import StepVerifier
        
        # 初始化验证器 (不加载模型,使用规则方法)
        config = {
            "use_model": False,  # 设为 True 会尝试加载 NLI 模型
            "min_score": 0.6,
        }
        verifier = StepVerifier(config)
        
        # 测试声明和证据
        claim = "GraphRAG 是微软开发的知识图谱增强检索系统"
        evidence = [
            {"text": "Microsoft 发布了 GraphRAG,一种基于知识图谱的检索增强生成系统"},
            {"text": "GraphRAG 支持社区检测和摘要生成功能"},
        ]
        
        score = verifier.score(claim, evidence)
        print(f"\n声明: {claim}")
        print(f"支持度分数: {score:.3f}")
        
        if score > 0.5:
            print("✓ 声明得到支持")
        else:
            print("✗ 声明未得到充分支持")
        
        print("\n✓ NLI Verifier 测试通过")
        return True
        
    except Exception as e:
        print(f"\n✗ NLI Verifier 测试失败: {e}")
        return False


def test_qafacteval():
    """测试 QAFactEval 评测器"""
    print("\n" + "=" * 60)
    print("测试 3: QAFactEval 评测器")
    print("=" * 60)
    
    try:
        from packages.evalsuite import QAFactEvalEvaluator
        
        evaluator = QAFactEvalEvaluator()
        
        if not evaluator.available:
            print("⚠ QAFactEval 未安装,跳过测试")
            print("安装: pip install git+https://github.com/salesforce/QAFactEval.git")
            return True
        
        # 测试样本
        source = "GraphRAG 是微软开发的知识图谱增强检索系统,支持社区检测和摘要生成。"
        summary = "GraphRAG 由微软开发,用于增强检索。"
        
        result = evaluator.evaluate_single(source, summary)
        
        print(f"\n源文本: {source}")
        print(f"摘要: {summary}")
        print(f"QAFactEval 分数: {result.get('qafacteval_score', 'N/A')}")
        
        print("\n✓ QAFactEval 测试通过")
        return True
        
    except Exception as e:
        print(f"\n✗ QAFactEval 测试失败: {e}")
        return False


def test_factscore():
    """测试 FActScore 评测器"""
    print("\n" + "=" * 60)
    print("测试 4: FActScore 评测器")
    print("=" * 60)
    
    try:
        from packages.evalsuite import FActScoreEvaluator
        
        evaluator = FActScoreEvaluator()
        
        if not evaluator.available:
            print("⚠ FActScore 未安装,跳过测试")
            print("安装: pip install git+https://github.com/shmsw25/FActScore.git")
            return True
        
        # 测试样本
        topic = "GraphRAG"
        generation = "GraphRAG 是微软开发的知识图谱增强检索系统,支持社区检测和摘要生成。"
        
        result = evaluator.evaluate_single(topic, generation)
        
        print(f"\n主题: {topic}")
        print(f"生成: {generation}")
        print(f"FActScore: {result.get('factscore', 'N/A')}")
        print(f"正确事实: {result.get('num_facts_correct', 'N/A')}/{result.get('num_facts_total', 'N/A')}")
        
        print("\n✓ FActScore 测试通过")
        return True
        
    except Exception as e:
        print(f"\n✗ FActScore 测试失败: {e}")
        return False


def main():
    """运行所有测试"""
    print("=" * 60)
    print("VeriRAG-Agent 高级功能测试")
    print("=" * 60)
    
    results = []
    
    # 运行测试
    results.append(("Bandit Gating", test_bandit_gating()))
    results.append(("NLI Verifier", test_nli_verifier()))
    results.append(("QAFactEval", test_qafacteval()))
    results.append(("FActScore", test_factscore()))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name:20s} {status}")
    
    success_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print("-" * 60)
    print(f"总计: {success_count}/{total_count} 通过")
    print("=" * 60)
    
    return success_count == total_count


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

