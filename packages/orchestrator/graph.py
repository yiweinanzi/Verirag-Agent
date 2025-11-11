"""
VeriRAG LangGraph 编排
定义完整的 RAG 流程图
"""

from typing import Dict, Any, TypedDict, Annotated, Sequence
from loguru import logger
import operator


class GraphState(TypedDict):
    """图状态定义"""
    query: str
    recipe: Dict[str, Any]
    evidence: Sequence[Dict[str, Any]]
    answer: str
    claims: Sequence[Dict[str, Any]]
    verifier_score: float
    safety_check: Dict[str, Any]
    trace_id: str
    iteration: int
    max_iterations: int
    error: str


class VeriRAGGraph:
    """
    VeriRAG 流程图
    
    流程:
    1. 安全检查 (输入)
    2. Gating (决定检索策略)
    3. 检索 (三重检索融合)
    4. 生成
    5. 验证
    6. 安全检查 (输出)
    7. Schema 验证
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化图
        
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 初始化各组件
        self._init_components()
        
        # 构建图
        self.graph = self._build_graph()
    
    def _init_components(self):
        """初始化组件"""
        from ..retrievers import HybridRetriever
        from ..gating import SelfReflectiveGating
        from ..verifier import StepVerifier
        from ..security import guardrails, SchemaValidator
        
        # 检索器
        self.retriever = HybridRetriever(
            dense_config=self.config.get("retrieval", {}).get("dense"),
            graph_config=self.config.get("retrieval", {}).get("graph"),
            structured_config=self.config.get("retrieval", {}).get("structured"),
            reranker_config=self.config.get("retrieval", {}).get("reranker"),
        )
        
        # Gating
        self.gating = SelfReflectiveGating(self.config.get("gating", {}))
        
        # Verifier
        self.verifier = StepVerifier(self.config.get("verification", {}))
        
        # Schema 验证器
        schema_file = self.config.get("security", {}).get("json_schema", {}).get("schema_file")
        if schema_file:
            self.schema_validator = SchemaValidator(schema_file)
        else:
            self.schema_validator = None
        
        logger.info("All components initialized")
    
    def _build_graph(self):
        """构建 LangGraph"""
        try:
            from langgraph.graph import StateGraph, END
            
            # 创建图
            workflow = StateGraph(GraphState)
            
            # 添加节点
            workflow.add_node("safety_check_input", self.safety_check_input)
            workflow.add_node("gating", self.gating_node)
            workflow.add_node("retrieve", self.retrieve_node)
            workflow.add_node("generate", self.generate_node)
            workflow.add_node("verify", self.verify_node)
            workflow.add_node("safety_check_output", self.safety_check_output)
            workflow.add_node("schema_validate", self.schema_validate_node)
            
            # 添加边
            workflow.set_entry_point("safety_check_input")
            
            workflow.add_edge("safety_check_input", "gating")
            workflow.add_edge("gating", "retrieve")
            workflow.add_edge("retrieve", "generate")
            workflow.add_edge("generate", "verify")
            
            # 条件边：验证后决定是否重试
            workflow.add_conditional_edges(
                "verify",
                self.should_retry,
                {
                    "retry": "retrieve",
                    "continue": "safety_check_output",
                }
            )
            
            workflow.add_edge("safety_check_output", "schema_validate")
            workflow.add_edge("schema_validate", END)
            
            # 编译
            graph = workflow.compile()
            
            logger.info("LangGraph compiled successfully")
            
            return graph
            
        except ImportError:
            logger.error("langgraph not installed")
            raise
    
    def safety_check_input(self, state: GraphState) -> GraphState:
        """输入安全检查"""
        from ..security import guardrails
        
        logger.info("Checking input safety")
        
        safety_result = guardrails(
            state["query"],
            role="user",
            llama_guard_config=self.config.get("security", {}).get("llama_guard3"),
            owasp_config=self.config.get("security", {}).get("owasp_checks"),
        )
        
        if not safety_result["passed"]:
            logger.warning(f"Input safety check failed: {safety_result['issues']}")
            state["error"] = "Input failed safety check"
        
        state["safety_check"] = safety_result
        
        return state
    
    def gating_node(self, state: GraphState) -> GraphState:
        """Gating 节点"""
        logger.info("Planning retrieval strategy")
        
        recipe = self.gating.plan(state["query"])
        state["recipe"] = recipe.to_dict()
        
        return state
    
    def retrieve_node(self, state: GraphState) -> GraphState:
        """检索节点"""
        logger.info("Retrieving evidence")
        
        results = self.retriever.retrieve(state["query"], state["recipe"])
        
        state["evidence"] = [r.to_dict() for r in results]
        
        logger.info(f"Retrieved {len(results)} evidence items")
        
        return state
    
    def generate_node(self, state: GraphState) -> GraphState:
        """生成节点"""
        logger.info("Generating answer")
        
        # 这里需要调用实际的 LLM
        # 简化实现：返回占位符
        state["answer"] = "这是生成的答案 (需要接入实际 LLM)"
        
        return state
    
    def verify_node(self, state: GraphState) -> GraphState:
        """验证节点"""
        logger.info("Verifying answer")
        
        score, claims = self.verifier.score_chain(
            state["answer"],
            state["evidence"],
        )
        
        state["verifier_score"] = score
        state["claims"] = [c.to_dict() for c in claims]
        
        logger.info(f"Verification score: {score:.3f}")
        
        return state
    
    def should_retry(self, state: GraphState) -> str:
        """决定是否重试"""
        min_score = self.config.get("verification", {}).get("min_verifier_score", 0.62)
        max_iter = state.get("max_iterations", 2)
        current_iter = state.get("iteration", 0)
        
        if state["verifier_score"] >= min_score:
            return "continue"
        
        if current_iter >= max_iter:
            logger.warning("Max iterations reached")
            return "continue"
        
        logger.info(f"Retrying (iteration {current_iter + 1}/{max_iter})")
        state["iteration"] = current_iter + 1
        
        return "retry"
    
    def safety_check_output(self, state: GraphState) -> GraphState:
        """输出安全检查"""
        from ..security import guardrails
        
        logger.info("Checking output safety")
        
        safety_result = guardrails(
            state["answer"],
            role="assistant",
            llama_guard_config=self.config.get("security", {}).get("llama_guard3"),
            owasp_config=self.config.get("security", {}).get("owasp_checks"),
        )
        
        state["safety_check"] = safety_result
        
        return state
    
    def schema_validate_node(self, state: GraphState) -> GraphState:
        """Schema 验证节点"""
        if not self.schema_validator:
            return state
        
        logger.info("Validating output schema")
        
        # 构建输出
        output = {
            "answer": state["answer"],
            "citations": [],  # 从 evidence 提取
            "claims": state["claims"],
            "evidence": state["evidence"],
            "metadata": {
                "verifier_score": state["verifier_score"],
                "retrieval_strategy": state["recipe"],
                "safety_check": state["safety_check"],
                "trace_id": state.get("trace_id", ""),
            }
        }
        
        # 验证并修复
        try:
            validated = self.schema_validator.validate_and_fix(output)
            logger.info("Schema validation passed")
        except Exception as e:
            logger.error(f"Schema validation failed: {e}")
        
        return state
    
    def run(self, query: str, trace_id: str = None) -> Dict[str, Any]:
        """
        运行图
        
        Args:
            query: 查询
            trace_id: 追踪 ID
            
        Returns:
            最终结果
        """
        import uuid
        
        if trace_id is None:
            trace_id = str(uuid.uuid4())
        
        # 初始状态
        initial_state = {
            "query": query,
            "recipe": {},
            "evidence": [],
            "answer": "",
            "claims": [],
            "verifier_score": 0.0,
            "safety_check": {},
            "trace_id": trace_id,
            "iteration": 0,
            "max_iterations": self.config.get("verification", {}).get("max_iterations", 2),
            "error": "",
        }
        
        # 运行图
        final_state = self.graph.invoke(initial_state)
        
        return final_state


def create_rag_graph(config: Dict[str, Any]) -> VeriRAGGraph:
    """
    创建 RAG 图
    
    Args:
        config: 配置字典
        
    Returns:
        VeriRAGGraph 实例
    """
    return VeriRAGGraph(config)

