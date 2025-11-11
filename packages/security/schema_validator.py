"""
JSON Schema 验证器
确保输出符合预定义的结构
"""

from typing import Dict, Any, Optional
import json
from pathlib import Path
from loguru import logger


class SchemaValidator:
    """JSON Schema 验证器"""
    
    def __init__(self, schema_path: str):
        """
        初始化验证器
        
        Args:
            schema_path: Schema 文件路径
        """
        self.schema_path = schema_path
        self.schema = self._load_schema()
    
    def _load_schema(self) -> Dict[str, Any]:
        """加载 Schema"""
        try:
            with open(self.schema_path, 'r', encoding='utf-8') as f:
                schema = json.load(f)
            logger.info(f"Loaded schema from {self.schema_path}")
            return schema
        except Exception as e:
            logger.error(f"Failed to load schema: {e}")
            raise
    
    def validate(self, instance: Dict[str, Any], strict: bool = True) -> Dict[str, Any]:
        """
        验证实例
        
        Args:
            instance: 待验证的实例
            strict: 是否严格模式
            
        Returns:
            验证结果
        """
        try:
            import jsonschema
            
            # 验证
            jsonschema.validate(instance=instance, schema=self.schema)
            
            return {
                "valid": True,
                "errors": [],
            }
        
        except jsonschema.ValidationError as e:
            logger.warning(f"Schema validation failed: {e.message}")
            
            if strict:
                raise
            
            return {
                "valid": False,
                "errors": [
                    {
                        "message": e.message,
                        "path": list(e.path),
                        "schema_path": list(e.schema_path),
                    }
                ],
            }
        
        except Exception as e:
            logger.error(f"Validation error: {e}")
            
            if strict:
                raise
            
            return {
                "valid": False,
                "errors": [{"message": str(e)}],
            }
    
    def validate_and_fix(self, instance: Dict[str, Any]) -> Dict[str, Any]:
        """
        验证并尝试修复
        
        Args:
            instance: 待验证的实例
            
        Returns:
            修复后的实例
        """
        result = self.validate(instance, strict=False)
        
        if result["valid"]:
            return instance
        
        # 尝试修复常见问题
        fixed = instance.copy()
        
        # 补充缺失的必需字段
        if "required" in self.schema:
            for field in self.schema["required"]:
                if field not in fixed:
                    # 根据类型添加默认值
                    field_schema = self.schema.get("properties", {}).get(field, {})
                    field_type = field_schema.get("type", "string")
                    
                    if field_type == "string":
                        fixed[field] = ""
                    elif field_type == "array":
                        fixed[field] = []
                    elif field_type == "object":
                        fixed[field] = {}
                    elif field_type == "number":
                        fixed[field] = 0.0
                    elif field_type == "integer":
                        fixed[field] = 0
                    elif field_type == "boolean":
                        fixed[field] = False
                    
                    logger.info(f"Added missing field: {field}")
        
        # 再次验证
        result = self.validate(fixed, strict=False)
        
        if result["valid"]:
            logger.info("Successfully fixed schema validation errors")
        else:
            logger.warning("Could not fix all schema validation errors")
        
        return fixed


def validate_output(
    output: Dict[str, Any],
    schema_path: str,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    验证输出
    
    Args:
        output: 输出字典
        schema_path: Schema 文件路径
        strict: 是否严格模式
        
    Returns:
        验证结果
    """
    validator = SchemaValidator(schema_path)
    return validator.validate(output, strict=strict)


def ensure_valid_output(
    output: Dict[str, Any],
    schema_path: str,
) -> Dict[str, Any]:
    """
    确保输出有效
    
    如果验证失败，尝试修复
    
    Args:
        output: 输出字典
        schema_path: Schema 文件路径
        
    Returns:
        有效的输出
    """
    validator = SchemaValidator(schema_path)
    return validator.validate_and_fix(output)

