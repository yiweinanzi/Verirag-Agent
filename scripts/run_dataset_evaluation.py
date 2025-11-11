#!/usr/bin/env python3
"""
在真实数据集上运行完整评测
使用 CMRC2018 和 DuReader-Triplet 数据集
"""

import os
import sys
from pathlib import Path
import json
import time
from typing import List, Dict, Any
from datetime import datetime
import random

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from loguru import logger
from datasets import load_from_disk

# 设置离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'


class DatasetEvaluator:
    """数据集评测器"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "system": "VeriRAG-Agent",
            "models": {
                "embedding": "Qwen3-Embedding-8B (4096-dim)",
                "reranker": "Qwen3-Reranker-8B",
            },
            "datasets": {},
            "metrics": {},
        }
        
        # 加载数据集
        self.load_datasets()
        
        # 延迟加载模型
        self.embedding_model = None
        self.reranker_model = None
        self.reranker_tokenizer = None
        self.device = None
    
    def load_datasets(self):
        """加载数据集"""
        logger.info("加载数据集...")
        
        # CMRC2018 - 中文阅读理解
        self.cmrc = load_from_disk("data/datasets/CMRC2018")
        logger.info(f"✅ CMRC2018: {len(self.cmrc['validation'])} 验证样本")
        
        # DuReader-Triplet - 检索三元组
        self.dureader = load_from_disk("data/datasets/DuReader-Triplet")
        logger.info(f"✅ DuReader-Triplet: {len(self.dureader['train'])} 训练样本")
        
        self.results["datasets"] = {
            "CMRC2018_validation": len(self.cmrc['validation']),
            "DuReader_Triplet_train": len(self.dureader['train']),
        }
    
    def get_embedding_model(self):
        """获取 Embedding 模型"""
        if self.embedding_model is None:
            from sentence_transformers import SentenceTransformer
            import torch
            
            logger.info("加载 Qwen3-Embedding-8B...")
            device = 'cuda' if (self.use_gpu and torch.cuda.is_available()) else 'cpu'
            self.embedding_model = SentenceTransformer(
                "models/Qwen3-Embedding-8B",
                device=device
            )
            logger.info(f"✅ Embedding 模型已加载到 {device}")
        
        return self.embedding_model
    
    def get_reranker_model(self):
        """获取 Reranker 模型"""
        if self.reranker_model is None:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            logger.info("加载 Qwen3-Reranker-8B...")
            
            # 释放 Embedding 模型显存
            if self.embedding_model is not None:
                logger.info("释放 Embedding 模型显存...")
                del self.embedding_model
                self.embedding_model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            self.reranker_tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-Reranker-8B")
            if self.reranker_tokenizer.pad_token is None:
                self.reranker_tokenizer.pad_token = self.reranker_tokenizer.eos_token
            
            self.reranker_model = AutoModelForSequenceClassification.from_pretrained(
                "models/Qwen3-Reranker-8B"
            )
            self.reranker_model.eval()
            
            self.device = torch.device('cuda' if (self.use_gpu and torch.cuda.is_available()) else 'cpu')
            self.reranker_model.to(self.device)
            logger.info(f"✅ Reranker 模型已加载到 {self.device}")
        
        return self.reranker_model, self.reranker_tokenizer
    
    def evaluate_retrieval_triplet(self, num_samples: int = 100):
        """评测检索任务 - DuReader Triplet"""
        logger.info("\n" + "="*80)
        logger.info("评测任务 1: 检索三元组 (DuReader-Triplet)")
        logger.info("="*80)
        
        model = self.get_embedding_model()
        
        # 随机采样
        samples = random.sample(list(self.dureader['train']), min(num_samples, len(self.dureader['train'])))
        
        correct = 0
        total = 0
        latencies = []
        scores_positive = []
        scores_negative = []
        
        for i, sample in enumerate(samples):
            if (i + 1) % 20 == 0:
                logger.info(f"进度: {i+1}/{len(samples)}")
            
            anchor = sample['anchor']
            positive = sample['positive']
            negative = sample['negative']
            
            start = time.time()
            
            # 编码
            anchor_vec = model.encode([anchor], normalize_embeddings=True)[0]
            positive_vec = model.encode([positive], normalize_embeddings=True)[0]
            negative_vec = model.encode([negative], normalize_embeddings=True)[0]
            
            # 计算相似度
            pos_score = float(np.dot(anchor_vec, positive_vec))
            neg_score = float(np.dot(anchor_vec, negative_vec))
            
            latency = time.time() - start
            latencies.append(latency)
            scores_positive.append(pos_score)
            scores_negative.append(neg_score)
            
            # 判断是否正确 (positive 分数应该高于 negative)
            if pos_score > neg_score:
                correct += 1
            total += 1
        
        accuracy = correct / total
        avg_latency = np.mean(latencies)
        avg_pos_score = np.mean(scores_positive)
        avg_neg_score = np.mean(scores_negative)
        margin = avg_pos_score - avg_neg_score
        
        results = {
            "task": "retrieval_triplet",
            "dataset": "DuReader-Triplet",
            "num_samples": total,
            "accuracy": accuracy,
            "avg_latency_ms": avg_latency * 1000,
            "avg_positive_score": avg_pos_score,
            "avg_negative_score": avg_neg_score,
            "score_margin": margin,
        }

