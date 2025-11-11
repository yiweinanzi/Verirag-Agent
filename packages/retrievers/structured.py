"""
结构化检索器实现
支持 Elasticsearch BM25 和 PostgreSQL FTS
"""

from typing import List, Dict, Any, Optional
from loguru import logger

from .base import BaseRetriever, RetrievalResult, RetrieverType


class StructuredRetriever(BaseRetriever):
    """结构化检索器 (BM25/FTS)"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.engine = config.get("engine", "elasticsearch")
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 9200)
        self.index_name = config.get("index_name", "verirag_docs")
        
        self._init_client()
    
    def _get_retriever_type(self) -> RetrieverType:
        return RetrieverType.STRUCTURED
    
    def _init_client(self):
        """初始化客户端"""
        if self.engine == "elasticsearch":
            self._init_elasticsearch()
        elif self.engine == "postgres-fts":
            self._init_postgres()
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")
    
    def _init_elasticsearch(self):
        """初始化 Elasticsearch 客户端"""
        try:
            from elasticsearch import Elasticsearch
            
            logger.info(f"Connecting to Elasticsearch at {self.host}:{self.port}")
            self.client = Elasticsearch([f"http://{self.host}:{self.port}"])
            
            # 检查连接
            if not self.client.ping():
                logger.warning("Elasticsearch is not reachable")
            else:
                logger.info("Elasticsearch connected successfully")
            
            # 创建索引（如果不存在）
            self._create_es_index()
            
        except Exception as e:
            logger.error(f"Failed to initialize Elasticsearch: {e}")
            raise
    
    def _create_es_index(self):
        """创建 Elasticsearch 索引"""
        if not self.client.indices.exists(index=self.index_name):
            logger.info(f"Creating index: {self.index_name}")
            
            # 定义映射
            mapping = {
                "mappings": {
                    "properties": {
                        "text": {
                            "type": "text",
                            "analyzer": "standard",
                        },
                        "source": {
                            "type": "keyword",
                        },
                        "metadata": {
                            "type": "object",
                            "enabled": True,
                        },
                    }
                },
                "settings": {
                    "index": {
                        "similarity": {
                            "default": {
                                "type": "BM25",
                            }
                        }
                    }
                }
            }
            
            self.client.indices.create(index=self.index_name, body=mapping)
            logger.info(f"Index {self.index_name} created")
    
    def _init_postgres(self):
        """初始化 PostgreSQL FTS 客户端"""
        try:
            import psycopg
            
            logger.info(f"Connecting to PostgreSQL at {self.host}:{self.port}")
            self.conn = psycopg.connect(
                host=self.host,
                port=self.port,
                dbname="verirag",
                user="postgres",
                password="postgres",
            )
            self.cursor = self.conn.cursor()
            
            # 创建表
            self._create_pg_table()
            
            logger.info("PostgreSQL connected successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL: {e}")
            raise
    
    def _create_pg_table(self):
        """创建 PostgreSQL FTS 表"""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                text TEXT,
                source TEXT,
                metadata JSONB,
                text_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
            )
        """)
        
        # 创建 GIN 索引
        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS documents_text_vector_idx 
            ON documents USING GIN (text_vector)
        """)
        
        self.conn.commit()
    
    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """执行结构化检索"""
        if self.engine == "elasticsearch":
            return self._search_elasticsearch(query, top_k)
        elif self.engine == "postgres-fts":
            return self._search_postgres(query, top_k)
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")
    
    def _search_elasticsearch(self, query: str, top_k: int) -> List[RetrievalResult]:
        """Elasticsearch BM25 检索"""
        search_body = {
            "query": {
                "match": {
                    "text": {
                        "query": query,
                        "operator": "or",
                    }
                }
            },
            "size": top_k,
        }
        
        response = self.client.search(index=self.index_name, body=search_body)
        
        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            results.append(RetrievalResult(
                text=source["text"],
                source=source.get("source", "unknown"),
                score=hit["_score"],
                retriever_type=self.retriever_type,
                metadata=source.get("metadata", {}),
            ))
        
        return results
    
    def _search_postgres(self, query: str, top_k: int) -> List[RetrievalResult]:
        """PostgreSQL FTS 检索"""
        self.cursor.execute("""
            SELECT text, source, metadata, 
                   ts_rank(text_vector, to_tsquery('english', %s)) AS score
            FROM documents
            WHERE text_vector @@ to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
        """, (query, query, top_k))
        
        results = []
        for row in self.cursor.fetchall():
            text, source, metadata, score = row
            results.append(RetrievalResult(
                text=text,
                source=source,
                score=float(score),
                retriever_type=self.retriever_type,
                metadata=metadata or {},
            ))
        
        return results
    
    def index(self, documents: List[Dict[str, Any]]) -> None:
        """索引文档"""
        if self.engine == "elasticsearch":
            self._index_elasticsearch(documents)
        elif self.engine == "postgres-fts":
            self._index_postgres(documents)
    
    def _index_elasticsearch(self, documents: List[Dict[str, Any]]) -> None:
        """Elasticsearch 批量索引"""
        from elasticsearch.helpers import bulk
        
        logger.info(f"Indexing {len(documents)} documents to Elasticsearch")
        
        actions = [
            {
                "_index": self.index_name,
                "_source": doc,
            }
            for doc in documents
        ]
        
        success, failed = bulk(self.client, actions)
        logger.info(f"Indexed {success} documents, {failed} failed")
    
    def _index_postgres(self, documents: List[Dict[str, Any]]) -> None:
        """PostgreSQL 批量索引"""
        import json
        
        logger.info(f"Indexing {len(documents)} documents to PostgreSQL")
        
        for doc in documents:
            self.cursor.execute("""
                INSERT INTO documents (text, source, metadata)
                VALUES (%s, %s, %s)
            """, (doc["text"], doc.get("source", ""), json.dumps(doc.get("metadata", {}))))
        
        self.conn.commit()
        logger.info(f"Indexed {len(documents)} documents")

