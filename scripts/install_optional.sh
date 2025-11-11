#!/bin/bash
# 安装可选依赖

set -e

echo "=========================================="
echo "VeriRAG-Agent 可选依赖安装"
echo "=========================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 1. RAGatouille (ColBERT)
echo -e "${YELLOW}1. 安装 RAGatouille (ColBERT 晚交互检索)${NC}"
read -p "是否安装? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "安装 RAGatouille..."
    pip install ragatouille --no-deps -q
    echo -e "${GREEN}✓ RAGatouille 已安装${NC}"
else
    echo "跳过 RAGatouille"
fi
echo ""

# 2. QAFactEval
echo -e "${YELLOW}2. 安装 QAFactEval (基于 QA 的事实一致性评估)${NC}"
read -p "是否安装? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "安装 QAFactEval..."
    pip install git+https://github.com/salesforce/QAFactEval.git -q
    echo -e "${GREEN}✓ QAFactEval 已安装${NC}"
else
    echo "跳过 QAFactEval"
fi
echo ""

# 3. FActScore
echo -e "${YELLOW}3. 安装 FActScore (细粒度原子事实评估)${NC}"
read -p "是否安装? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "安装 FActScore..."
    pip install git+https://github.com/shmsw25/FActScore.git -q
    echo -e "${GREEN}✓ FActScore 已安装${NC}"
else
    echo "跳过 FActScore"
fi
echo ""

# 4. Cohere (可选 Reranker API)
echo -e "${YELLOW}4. 安装 Cohere SDK (Rerank API)${NC}"
read -p "是否安装? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "安装 Cohere..."
    pip install cohere -q
    echo -e "${GREEN}✓ Cohere 已安装${NC}"
else
    echo "跳过 Cohere"
fi
echo ""

echo "=========================================="
echo -e "${GREEN}可选依赖安装完成!${NC}"
echo "=========================================="
echo ""
echo "已安装的包:"
pip list | grep -E "ragatouille|qafacteval|factscore|cohere" || echo "无"
echo ""

