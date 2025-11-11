#!/usr/bin/env python3
"""
使用本地模型构建 GraphRAG 索引
"""

import os
import sys
from pathlib import Path
import json
import re
from typing import List, Dict, Any, Tuple
from collections import defaultdict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from loguru import logger


def load_documents(input_dir: str) -> List[Dict[str, Any]]:
    """加载文档"""
    documents = []
    input_path = Path(input_dir)
    
    logger.info(f"从 {input_dir} 加载文档...")
    
    for file_path in input_path.glob("*.txt"):
        logger.info(f"读取文件: {file_path.name}")
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        documents.append({
            "id": file_path.stem,
            "text": content,
            "source": file_path.name,
        })
    
    logger.info(f"加载了 {len(documents)} 个文档")
    return documents


def extract_entities_simple(text: str) -> List[Dict[str, str]]:
    """简单的实体提取 (基于规则)"""
    entities = []
    
    # 提取专有名词 (大写开头的词组)
    # 中文: 提取常见的实体模式
    patterns = [
        r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',  # 英文专有名词
        r'(GraphRAG|ColBERT|FAISS|RAG|BGE|Qwen\d*|OpenAI|Microsoft|BERT)',  # 技术名词
        r'([\u4e00-\u9fa5]{2,}(?:系统|模型|算法|方法|技术|平台|框架|工具))',  # 中文技术术语
    ]
    
    entity_set = set()
    for pattern in patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if isinstance(match, tuple):
                match = match[0]
            if len(match) > 1:
                entity_set.add(match)
    
    # 转换为实体字典
    for entity in entity_set:
        entities.append({
            "name": entity,
            "type": "CONCEPT",  # 简化类型
        })
    
    return entities


def extract_relationships_simple(text: str, entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """简单的关系提取 (基于共现)"""
    relationships = []
    entity_names = [e["name"] for e in entities]
    
    # 按句子分割
    sentences = re.split(r'[。！？\n]', text)
    
    for sentence in sentences:
        # 找出句子中出现的实体
        entities_in_sentence = [e for e in entity_names if e in sentence]
        
        # 如果有多个实体,创建关系
        if len(entities_in_sentence) >= 2:
            for i in range(len(entities_in_sentence) - 1):
                for j in range(i + 1, len(entities_in_sentence)):
                    relationships.append({
                        "source": entities_in_sentence[i],
                        "target": entities_in_sentence[j],
                        "type": "RELATED_TO",
                        "description": sentence.strip()[:100],
                    })
    
    return relationships


def build_knowledge_graph(documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """构建知识图谱"""
    logger.info("构建知识图谱...")
    
    all_entities = []
    all_relationships = []
    entity_to_docs = defaultdict(list)
    
    for doc in documents:
        doc_id = doc["id"]
        text = doc["text"]
        
        # 提取实体
        entities = extract_entities_simple(text)
        logger.info(f"文档 {doc_id}: 提取了 {len(entities)} 个实体")
        
        # 提取关系
        relationships = extract_relationships_simple(text, entities)
        logger.info(f"文档 {doc_id}: 提取了 {len(relationships)} 个关系")
        
        # 记录实体所属文档
        for entity in entities:
            entity_to_docs[entity["name"]].append(doc_id)
        
        all_entities.extend(entities)
        all_relationships.extend(relationships)
    
    # 去重实体
    unique_entities = {}
    for entity in all_entities:
        name = entity["name"]
        if name not in unique_entities:
            unique_entities[name] = {
                "name": name,
                "type": entity["type"],
                "documents": entity_to_docs[name],
                "count": len(entity_to_docs[name]),
            }
    
    logger.info(f"总计: {len(unique_entities)} 个唯一实体, {len(all_relationships)} 个关系")
    
    return {
        "entities": list(unique_entities.values()),
        "relationships": all_relationships,
    }


def detect_communities_simple(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
    """简单的社区检测 (基于连接度)"""
    logger.info("进行社区检测...")
    
    # 构建邻接表
    adjacency = defaultdict(set)
    for rel in graph["relationships"]:
        adjacency[rel["source"]].add(rel["target"])
        adjacency[rel["target"]].add(rel["source"])
    
    # 简单的连通分量检测
    visited = set()
    communities = []
    
    def dfs(node, community):
        if node in visited:
            return
        visited.add(node)
        community.add(node)
        for neighbor in adjacency[node]:
            dfs(neighbor, community)
    
    for entity in graph["entities"]:
        name = entity["name"]
        if name not in visited:
            community = set()
            dfs(name, community)
            if len(community) > 1:  # 至少2个实体
                communities.append({
                    "id": f"community_{len(communities)}",
                    "entities": list(community),
                    "size": len(community),
                })
    
    logger.info(f"检测到 {len(communities)} 个社区")
    return communities


def generate_community_summaries(communities: List[Dict[str, Any]], graph: Dict[str, Any]):
    """生成社区摘要"""
    logger.info("生成社区摘要...")
    
    summaries = []
    for community in communities:
        entities = community["entities"]
        
        # 简单摘要: 列出主要实体
        summary = f"该社区包含 {len(entities)} 个相关概念: " + ", ".join(entities[:10])
        if len(entities) > 10:
            summary += f" 等 {len(entities)} 个概念"
        
        summaries.append({
            "community_id": community["id"],
            "summary": summary,
            "entities": entities,
            "size": len(entities),
        })
    
    return summaries


def save_graphrag_index(graph: Dict[str, Any], communities: List[Dict[str, Any]], 
                        summaries: List[Dict[str, Any]], output_dir: str):
    """保存 GraphRAG 索引"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存图谱
    graph_file = output_path / "knowledge_graph.json"
    logger.info(f"保存知识图谱到: {graph_file}")
    with open(graph_file, 'w', encoding='utf-8') as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    
    # 保存社区
    communities_file = output_path / "communities.json"
    logger.info(f"保存社区到: {communities_file}")
    with open(communities_file, 'w', encoding='utf-8') as f:
        json.dump(communities, f, ensure_ascii=False, indent=2)
    
    # 保存摘要
    summaries_file = output_path / "community_summaries.json"
    logger.info(f"保存社区摘要到: {summaries_file}")
    with open(summaries_file, 'w', encoding='utf-8') as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    
    logger.info("GraphRAG 索引保存完成!")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="构建 GraphRAG 索引")
    parser.add_argument("--input", default="data/raw", help="输入目录")
    parser.add_argument("--output", default="data/processed/graphrag", help="输出目录")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("VeriRAG GraphRAG 索引构建 (本地模型)")
    logger.info("=" * 60)
    logger.info(f"输入目录: {args.input}")
    logger.info(f"输出目录: {args.output}")
    logger.info("=" * 60)

    # 1. 加载文档
    documents = load_documents(args.input)

    # 2. 构建知识图谱
    graph = build_knowledge_graph(documents)

    # 3. 社区检测
    communities = detect_communities_simple(graph)

    # 4. 生成摘要
    summaries = generate_community_summaries(communities, graph)

    # 5. 保存
    save_graphrag_index(graph, communities, summaries, args.output)

    logger.info("=" * 60)
    logger.info("GraphRAG 索引构建完成!")
    logger.info(f"实体数: {len(graph['entities'])}")
    logger.info(f"关系数: {len(graph['relationships'])}")
    logger.info(f"社区数: {len(communities)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

