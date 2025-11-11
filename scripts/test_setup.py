#!/usr/bin/env python3
"""
测试项目设置
验证所有模块是否可以正确导入
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试所有模块导入"""
    print("=" * 60)
    print("VeriRAG-Agent 设置测试")
    print("=" * 60)
    
    tests = []
    
    # 测试检索器
    try:
        from packages.retrievers import (
            BaseRetriever,
            DenseRetriever,
            GraphRetriever,
            StructuredRetriever,
            HybridRetriever,
        )
        tests.append(("✓ Retrievers", True))
    except Exception as e:
        tests.append(("✗ Retrievers", False, str(e)))
    
    # 测试 Gating
    try:
        from packages.gating import SelfReflectiveGating
        tests.append(("✓ Gating", True))
    except Exception as e:
        tests.append(("✗ Gating", False, str(e)))
    
    # 测试 Verifier
    try:
        from packages.verifier import StepVerifier, verified_generate
        tests.append(("✓ Verifier", True))
    except Exception as e:
        tests.append(("✗ Verifier", False, str(e)))
    
    # 测试 Security
    try:
        from packages.security import guardrails, SchemaValidator
        tests.append(("✓ Security", True))
    except Exception as e:
        tests.append(("✗ Security", False, str(e)))
    
    # 测试 Orchestrator
    try:
        from packages.orchestrator import create_rag_graph
        tests.append(("✓ Orchestrator", True))
    except Exception as e:
        tests.append(("✗ Orchestrator", False, str(e)))
    
    # 测试 Evalsuite
    try:
        from packages.evalsuite import RAGASEvaluator, CitationCoverageEvaluator
        tests.append(("✓ Evalsuite", True))
    except Exception as e:
        tests.append(("✗ Evalsuite", False, str(e)))
    
    # 打印结果
    print("\n模块导入测试:")
    print("-" * 60)
    
    success_count = 0
    for test in tests:
        if test[1]:
            print(f"  {test[0]}")
            success_count += 1
        else:
            print(f"  {test[0]}")
            if len(test) > 2:
                print(f"    错误: {test[2]}")
    
    print("-" * 60)
    print(f"通过: {success_count}/{len(tests)}")
    
    # 测试配置文件
    print("\n配置文件检查:")
    print("-" * 60)
    
    config_files = [
        "configs/app.yaml",
        "configs/eval.yaml",
        "configs/schema.output.json",
    ]
    
    for config_file in config_files:
        config_path = project_root / config_file
        if config_path.exists():
            print(f"  ✓ {config_file}")
        else:
            print(f"  ✗ {config_file} (不存在)")
    
    # 测试目录结构
    print("\n目录结构检查:")
    print("-" * 60)
    
    required_dirs = [
        "apps/rag_api",
        "packages/retrievers",
        "packages/gating",
        "packages/verifier",
        "packages/security",
        "packages/orchestrator",
        "packages/evalsuite",
        "data/raw",
        "data/processed",
        "logs",
        "scripts",
        "deploy",
    ]
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"  ✓ {dir_path}/")
        else:
            print(f"  ✗ {dir_path}/ (不存在)")
    
    print("=" * 60)
    print("测试完成!")
    print("=" * 60)
    
    return success_count == len(tests)


if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)

