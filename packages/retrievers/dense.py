"""
Dense 向量检索器实现
支持 FAISS 和 ColBERT
"""

import os
from typing import List, Dict, Any, Optional
import numpy as np
from loguru import logger

from .base import BaseRetriever, RetrievalResult, RetrieverType


class DenseRetriever(BaseRetriever):
    """Dense 向量检索器"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.engine = config.get("engine", "faiss")
        self.model_name = config.get("model_name", "BAAI/bge-base-zh-v1.5")
        self.index_path = config.get("index_path", "data/processed/faiss_index")
        
        self._init_encoder()
        self._init_index()
    
    def _get_retriever_type(self) -> RetrieverType:
        return RetrieverType.DENSE
    
    def _init_encoder(self):
        """初始化编码器"""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self.encoder = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _init_index(self):
        """初始化向量索引"""
        if self.engine == "faiss":
            self._init_faiss_index()
        elif self.engine == "colbert":
            self._init_colbert_index()
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")
    
    def _init_faiss_index(self):
        """初始化 FAISS 索引"""
        try:
            import faiss
            
            if os.path.exists(self.index_path):
                logger.info(f"Loading FAISS index from {self.index_path}")
                self.index = faiss.read_index(self.index_path)
                # 加载文档映射
                import pickle
                with open(f"{self.index_path}.meta", "rb") as f:
                    self.doc_store = pickle.load(f)
                logger.info(f"Loaded {self.index.ntotal} vectors")
            else:
                logger.warning(f"Index not found at {self.index_path}, creating empty index")
                # 获取向量维度
                dim = self.encoder.get_sentence_embedding_dimension()
                self.index = faiss.IndexFlatIP(dim)  # 内积相似度
                self.doc_store = []
        except Exception as e:
            logger.error(f"Failed to initialize FAISS index: {e}")
            raise
    
    def _init_colbert_index(self):
        """初始化 ColBERT 索引 (晚交互检索)"""
        try:
            from ragatouille import RAGPretrainedModel
            logger.info("Initializing ColBERT index")
            self.colbert_model = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
            self.index = None  # ColBERT 使用自己的索引管理
            self.doc_store = []
        except ImportError:
            logger.error("RAGatouille not installed. Install with: pip install ragatouille")
            raise
    
    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """执行向量检索"""
        if self.engine == "faiss":
            return self._search_faiss(query, top_k)
        elif self.engine == "colbert":
            return self._search_colbert(query, top_k)
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")
    
    def _search_faiss(self, query: str, top_k: int) -> List[RetrievalResult]:
        """FAISS 检索"""
        # 编码查询
        query_vec = self.encoder.encode([query], normalize_embeddings=True)
        
        # 检索
        scores, indices = self.index.search(query_vec, top_k)
        
        # 构建结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.doc_store):
                doc = self.doc_store[idx]
                results.append(RetrievalResult(
                    text=doc["text"],
                    source=doc["source"],
                    score=float(score),
                    retriever_type=self.retriever_type,
                    metadata=doc.get("metadata", {}),
                ))
        
        return results
    
    def _search_colbert(self, query: str, top_k: int) -> List[RetrievalResult]:
        """ColBERT 检索"""
        # ColBERT 实现 (需要 RAGatouille)
        results_raw = self.colbert_model.search(query, k=top_k)
        
        results = []
        for item in results_raw:
            results.append(RetrievalResult(
                text=item["content"],
                source=item.get("document_id", "unknown"),
                score=item["score"],
                retriever_type=self.retriever_type,
                metadata=item.get("metadata", {}),
            ))
        
        return results
    
    def index(self, documents: List[Dict[str, Any]]) -> None:
        """索引文档"""
        if self.engine == "faiss":
            self._index_faiss(documents)
        elif self.engine == "colbert":
            self._index_colbert(documents)
    
    def _index_faiss(self, documents: List[Dict[str, Any]]) -> None:
        """FAISS 索引文档"""
        import faiss
        import pickle
        
        logger.info(f"Indexing {len(documents)} documents with FAISS")
        
        # 提取文本
        texts = [doc["text"] for doc in documents]
        
        # 编码
        embeddings = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        
        # 添加到索引
        self.index.add(embeddings.astype(np.float32))
        
        # 保存文档
        self.doc_store.extend(documents)
        
        # 持久化
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(f"{self.index_path}.meta", "wb") as f:
            pickle.dump(self.doc_store, f)
        
        logger.info(f"Indexed {self.index.ntotal} vectors total")
    
    def _index_colbert(self, documents: List[Dict[str, Any]]) -> None:
        """ColBERT 索引文档"""
        logger.info(f"Indexing {len(documents)} documents with ColBERT")
        
        # ColBERT 索引
        texts = [doc["text"] for doc in documents]
        doc_ids = [doc.get("source", f"doc_{i}") for i, doc in enumerate(documents)]
        
        self.colbert_model.index(
            collection=texts,
            document_ids=doc_ids,
            index_name="verirag_colbert",
        )
        
        self.doc_store.extend(documents)
        logger.info(f"Indexed {len(self.doc_store)} documents")

