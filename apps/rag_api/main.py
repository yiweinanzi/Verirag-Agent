"""
VeriRAG FastAPI 主应用
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import yaml
from pathlib import Path
from loguru import logger
import sys

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add("logs/verirag.log", rotation="500 MB", level="DEBUG")

# 创建应用
app = FastAPI(
    title="VeriRAG API",
    description="可验证推理 + GraphRAG 的企业级检索智能体",
    version="0.1.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局配置
config = None
rag_graph = None


# 请求/响应模型
class QueryRequest(BaseModel):
    """查询请求"""
    query: str = Field(..., description="用户查询")
    trace_id: Optional[str] = Field(None, description="追踪ID")
    context: Optional[Dict[str, Any]] = Field(None, description="上下文信息")


class Citation(BaseModel):
    """引用"""
    id: str
    source: str
    text: str
    relevance_score: float
    retriever_type: str


class Claim(BaseModel):
    """声明"""
    claim_text: str
    supported: bool
    supporting_citations: List[str]
    confidence: float


class QueryResponse(BaseModel):
    """查询响应"""
    answer: str
    citations: List[Citation]
    claims: List[Claim]
    evidence: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    components: Dict[str, str]


@app.on_event("startup")
async def startup_event():
    """启动事件"""
    global config, rag_graph
    
    logger.info("Starting VeriRAG API...")
    
    # 加载配置
    config_path = Path("configs/app.yaml")
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info("Configuration loaded")
    else:
        logger.warning(f"Config file not found: {config_path}")
        config = {}
    
    # 初始化 RAG 图
    try:
        from packages.orchestrator import create_rag_graph
        rag_graph = create_rag_graph(config)
        logger.info("RAG graph initialized")
    except Exception as e:
        logger.error(f"Failed to initialize RAG graph: {e}")
        rag_graph = None


@app.get("/", response_model=HealthResponse)
async def root():
    """根路径"""
    return {
        "status": "running",
        "version": "0.1.0",
        "components": {
            "config": "loaded" if config else "not loaded",
            "rag_graph": "initialized" if rag_graph else "not initialized",
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """健康检查"""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "components": {
            "config": "ok" if config else "error",
            "rag_graph": "ok" if rag_graph else "error",
        }
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    执行查询
    
    Args:
        request: 查询请求
        
    Returns:
        查询响应
    """
    if not rag_graph:
        raise HTTPException(status_code=503, detail="RAG graph not initialized")
    
    logger.info(f"Processing query: {request.query[:100]}...")
    
    try:
        # 运行 RAG 图
        result = rag_graph.run(
            query=request.query,
            trace_id=request.trace_id,
        )
        
        # 构建响应
        response = QueryResponse(
            answer=result.get("answer", ""),
            citations=[],  # TODO: 从 evidence 构建
            claims=[Claim(**c) for c in result.get("claims", [])],
            evidence=result.get("evidence", []),
            metadata={
                "verifier_score": result.get("verifier_score", 0.0),
                "retrieval_strategy": result.get("recipe", {}),
                "safety_check": result.get("safety_check", {}),
                "trace_id": result.get("trace_id", ""),
            }
        )
        
        logger.info(f"Query completed: trace_id={result.get('trace_id')}")
        
        return response
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index")
async def index_documents(documents: List[Dict[str, Any]]):
    """
    索引文档
    
    Args:
        documents: 文档列表
        
    Returns:
        索引结果
    """
    if not rag_graph:
        raise HTTPException(status_code=503, detail="RAG graph not initialized")
    
    logger.info(f"Indexing {len(documents)} documents...")
    
    try:
        # 索引到各检索器
        rag_graph.retriever.index(documents)
        
        return {
            "status": "success",
            "indexed": len(documents),
        }
        
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

