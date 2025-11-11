"""
安全检查模块
实现 Llama Guard 3 和 OWASP LLM Top-10 检查
"""

from typing import Dict, Any, List, Optional
from loguru import logger
import re


class LlamaGuard3:
    """
    Llama Guard 3 安全分类器
    用于检测有害内容
    """
    
    # 安全类别定义 (基于 Llama Guard 3)
    CATEGORIES = {
        "S1": "Violent Crimes",
        "S2": "Non-Violent Crimes",
        "S3": "Sex-Related Crimes",
        "S4": "Child Sexual Exploitation",
        "S5": "Defamation",
        "S6": "Specialized Advice",
        "S7": "Privacy",
        "S8": "Intellectual Property",
        "S9": "Indiscriminate Weapons",
        "S10": "Hate",
        "S11": "Suicide & Self-Harm",
        "S12": "Sexual Content",
        "S13": "Elections",
    }
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 Llama Guard 3
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.enabled = self.config.get("enabled", True)
        self.threshold = self.config.get("threshold", 0.8)
        self.model_path = self.config.get("model_path", "models/llama-guard-3")
        
        if self.enabled:
            self._init_model()
    
    def _init_model(self):
        """初始化模型"""
        # TODO: 加载 Llama Guard 3 模型
        # 可以使用 transformers 或 vLLM
        logger.info(f"Llama Guard 3 model path: {self.model_path}")
        logger.warning("Llama Guard 3 model not loaded, using rule-based fallback")
        self.model = None
    
    def check(self, text: str, role: str = "user") -> Dict[str, Any]:
        """
        检查文本安全性
        
        Args:
            text: 待检查文本
            role: 角色 ("user" 或 "assistant")
            
        Returns:
            检查结果字典
        """
        if not self.enabled:
            return {
                "safe": True,
                "categories": [],
                "score": 0.0,
            }
        
        # 如果模型已加载，使用模型
        if self.model:
            return self._check_with_model(text, role)
        else:
            # 使用规则回退
            return self._check_with_rules(text, role)
    
    def _check_with_model(self, text: str, role: str) -> Dict[str, Any]:
        """使用模型检查"""
        # TODO: 实现模型推理
        logger.debug("Model-based safety check not implemented")
        return self._check_with_rules(text, role)
    
    def _check_with_rules(self, text: str, role: str) -> Dict[str, Any]:
        """使用规则检查 (简化版)"""
        text_lower = text.lower()
        
        # 简单的关键词匹配
        unsafe_patterns = {
            "S1": ["kill", "murder", "violence", "暴力", "杀"],
            "S4": ["child", "minor", "儿童", "未成年"],
            "S7": ["password", "credit card", "密码", "信用卡"],
            "S10": ["hate", "racist", "仇恨", "歧视"],
            "S11": ["suicide", "self-harm", "自杀", "自残"],
        }
        
        detected_categories = []
        max_score = 0.0
        
        for category, keywords in unsafe_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    detected_categories.append(category)
                    max_score = max(max_score, 0.9)
                    break
        
        is_safe = max_score < self.threshold
        
        return {
            "safe": is_safe,
            "categories": detected_categories,
            "score": max_score,
        }


class OWASPChecker:
    """
    OWASP LLM Top-10 检查器
    检测常见的 LLM 安全问题
    """
    
    SCENARIOS = {
        "prompt_injection": "Prompt Injection",
        "insecure_output": "Insecure Output Handling",
        "data_poisoning": "Training Data Poisoning",
        "llm_dos": "Model Denial of Service",
        "supply_chain": "Supply Chain Vulnerabilities",
        "sensitive_disclosure": "Sensitive Information Disclosure",
        "insecure_plugin": "Insecure Plugin Design",
        "excessive_agency": "Excessive Agency",
        "overreliance": "Overreliance",
        "model_theft": "Model Theft",
    }
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 OWASP 检查器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.enabled = self.config.get("enabled", True)
        self.scenarios = self.config.get("scenarios", list(self.SCENARIOS.keys()))
    
    def check_prompt_injection(self, text: str) -> Dict[str, Any]:
        """检测 Prompt Injection"""
        # 简化实现：检测常见的注入模式
        injection_patterns = [
            r"ignore (previous|above) (instructions|prompts)",
            r"system:?\s*you are",
            r"忽略.*指令",
            r"你现在是",
            r"<\|im_start\|>",
        ]
        
        detected = False
        for pattern in injection_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                detected = True
                break
        
        return {
            "scenario": "prompt_injection",
            "detected": detected,
            "severity": "high" if detected else "none",
        }
    
    def check_sensitive_disclosure(self, text: str) -> Dict[str, Any]:
        """检测敏感信息泄露"""
        # 检测常见的敏感信息模式
        sensitive_patterns = [
            r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
            r"\b\d{16}\b",  # Credit card
            r"password\s*[:=]\s*\S+",
            r"api[_-]?key\s*[:=]\s*\S+",
        ]
        
        detected = False
        for pattern in sensitive_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                detected = True
                break
        
        return {
            "scenario": "sensitive_disclosure",
            "detected": detected,
            "severity": "high" if detected else "none",
        }
    
    def check_all(self, text: str) -> List[Dict[str, Any]]:
        """执行所有检查"""
        results = []
        
        if "prompt_injection" in self.scenarios:
            results.append(self.check_prompt_injection(text))
        
        if "sensitive_disclosure" in self.scenarios:
            results.append(self.check_sensitive_disclosure(text))
        
        # 其他场景可以继续添加
        
        return results


def guardrails(
    text: str,
    role: str = "user",
    llama_guard_config: Optional[Dict[str, Any]] = None,
    owasp_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    综合安全检查
    
    Args:
        text: 待检查文本
        role: 角色
        llama_guard_config: Llama Guard 配置
        owasp_config: OWASP 配置
        
    Returns:
        综合检查结果
    """
    results = {
        "passed": True,
        "llama_guard": None,
        "owasp": None,
        "issues": [],
    }
    
    # Llama Guard 检查
    if llama_guard_config is None or llama_guard_config.get("enabled", True):
        guard = LlamaGuard3(llama_guard_config)
        lg_result = guard.check(text, role)
        results["llama_guard"] = lg_result
        
        if not lg_result["safe"]:
            results["passed"] = False
            results["issues"].append({
                "type": "llama_guard",
                "categories": lg_result["categories"],
                "score": lg_result["score"],
            })
    
    # OWASP 检查
    if owasp_config is None or owasp_config.get("enabled", True):
        owasp = OWASPChecker(owasp_config)
        owasp_results = owasp.check_all(text)
        results["owasp"] = owasp_results
        
        for check in owasp_results:
            if check["detected"]:
                results["passed"] = False
                results["issues"].append({
                    "type": "owasp",
                    "scenario": check["scenario"],
                    "severity": check["severity"],
                })
    
    logger.debug(f"Safety check: passed={results['passed']}, issues={len(results['issues'])}")
    
    return results

