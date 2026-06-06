# -*- coding: utf-8 -*-
"""
FastAPI API 服务模块

将 RAG 检索流程封装为 REST API 接口，提供：
  - POST /api/query    - 完整 RAG 问答（检索+生成）
  - POST /api/retrieve - 仅检索（不生成）
  - GET  /api/companies - 获取可用公司列表
  - GET  /api/health    - 健康检查

运行方式: uvicorn src.api_service:app --host 0.0.0.0 --port 8000
"""

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval import RAGGenerator, HybridRetriever, COMPANY_ABBREV_MAP
from query_processor import QueryProcessor
from conversation import ConversationManager

logger = logging.getLogger("api_service")
logger.setLevel(logging.INFO)

if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(_handler)

project_root = Path(__file__).resolve().parent.parent
vector_db_dir = project_root / "data" / "stock_data" / "databases" / "vector_dbs"

rag_generator: Optional[RAGGenerator] = None
query_processor: Optional[QueryProcessor] = None
conversations: dict = {}


# ==================== 请求模型 ====================

class QueryRequest(BaseModel):
    """RAG 问答请求"""
    query: str = Field(..., description="查询文本")
    company_name: Optional[str] = Field(None, description="限定公司名（可选）")
    top_n: int = Field(5, description="重排后返回条数", ge=1, le=20)
    conversation_id: Optional[str] = Field(None, description="对话ID（可选，不提供则自动生成）")


class RetrieveRequest(BaseModel):
    """仅检索请求"""
    query: str = Field(..., description="查询文本")
    company_name: Optional[str] = Field(None, description="限定公司名（可选）")
    top_n: int = Field(5, description="重排后返回条数", ge=1, le=20)


# ==================== 响应模型 ====================

class SourceInfo(BaseModel):
    """来源信息"""
    index: int
    source_file: str
    pages: List[int]
    company_name: str
    scores: dict


class QueryResponse(BaseModel):
    """RAG 问答响应"""
    answer: str
    sources: List[SourceInfo]
    query: str
    company_name: Optional[str]
    retrieved_count: int
    context_used_count: Optional[int] = None
    processing_time: float = 0.0
    conversation_id: Optional[str] = None


class RetrieveResultItem(BaseModel):
    """单条检索结果"""
    parent_text: str
    source_file: str
    pages: List[int]
    company_name: str
    child_id: str
    parent_key: str
    scores: dict


class RetrieveResponse(BaseModel):
    """仅检索响应"""
    results: List[RetrieveResultItem]
    query: str
    company_name: Optional[str]
    total_count: int


class CompanyInfo(BaseModel):
    """公司信息"""
    name: str
    display_name: str


class CompaniesResponse(BaseModel):
    """可用公司列表响应"""
    companies: List[CompanyInfo]
    total_count: int


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    vector_db_dir: str
    rag_generator_loaded: bool


# ==================== 生命周期管理 ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时初始化 RAGGenerator，关闭时清理资源"""
    global rag_generator

    logger.info("=" * 60)
    logger.info("[api_service] FastAPI 应用启动中...")
    logger.info("[api_service] 项目根目录: %s", project_root)
    logger.info("[api_service] 向量数据库目录: %s", vector_db_dir)

    if not vector_db_dir.exists():
        logger.warning("[api_service] 向量数据库目录不存在: %s", vector_db_dir)
    else:
        logger.info("[api_service] 向量数据库目录已确认存在")

    logger.info("[api_service] 开始初始化 RAGGenerator 实例...")
    start_time = time.time()
    rag_generator = RAGGenerator(vector_db_dir)
    elapsed = time.time() - start_time
    logger.info("[api_service] RAGGenerator 实例创建完成，耗时: %.2f 秒", elapsed)

    logger.info("[api_service] 开始初始化 QueryProcessor 实例...")
    query_processor = QueryProcessor()
    logger.info("[api_service] QueryProcessor 实例创建完成")
    logger.info("[api_service] FastAPI 应用启动完成")
    logger.info("=" * 60)

    yield

    logger.info("=" * 60)
    logger.info("[api_service] FastAPI 应用关闭中...")
    rag_generator = None
    logger.info("[api_service] RAGGenerator 实例已释放")
    logger.info("[api_service] FastAPI 应用已关闭")
    logger.info("=" * 60)


# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="企业知识库 RAG API",
    description="基于混合检索与 RAG 生成的企业财报问答服务",
    version="1.0.0",
    lifespan=lifespan,
)


# ==================== API 接口 ====================

@app.post("/api/query", response_model=QueryResponse, summary="完整 RAG 问答（检索+生成）")
async def api_query(request: QueryRequest):
    """
    完整 RAG 问答接口：执行混合检索 + gte-rerank-v2 重排 + 生成答案

    - **query**: 查询文本（必填）
    - **company_name**: 限定公司名（可选，不填则检索所有公司）
    - **top_n**: 重排后返回条数（默认5，范围1-20）
    - **conversation_id**: 对话ID（可选，不提供则自动生成）
    """
    logger.info("=" * 60)
    logger.info("[api_service] 收到 /api/query 请求")
    logger.info("[api_service] 查询: '%s'", request.query)
    logger.info("[api_service] 指定公司: %s", request.company_name or "全部")
    logger.info("[api_service] top_n: %d", request.top_n)

    conversation_id = request.conversation_id or str(uuid.uuid4())
    logger.info("[api_service] 对话ID: %s", conversation_id)

    if rag_generator is None:
        logger.error("[api_service] RAGGenerator 未初始化，无法处理请求")
        raise HTTPException(status_code=503, detail="RAGGenerator 未初始化，服务暂不可用")

    if conversation_id not in conversations:
        conversations[conversation_id] = ConversationManager()
        logger.info("[api_service] 创建新对话: %s", conversation_id)
    rag_generator.conversation_manager = conversations[conversation_id]

    try:
        start_time = time.time()

        intent = None
        mentioned_companies = None
        extracted_years = None

        if query_processor is not None:
            try:
                qp_result = query_processor.process(request.query)
                intent = qp_result.get("intent")
                mentioned_companies = qp_result.get("extracted_companies")
                extracted_years = qp_result.get("extracted_years")
                logger.info("[api_service] 意图识别: intent=%s, 公司=%s, 年份=%s",
                             intent, mentioned_companies, extracted_years)
                if intent == "out_of_domain" and qp_result.get("should_reject"):
                    elapsed = time.time() - start_time
                    return QueryResponse(
                        answer="抱歉，您的问题不在企业财报分析范围内，我无法回答。",
                        sources=[],
                        retrieved_count=0,
                        processing_time=round(elapsed, 3),
                        conversation_id=conversation_id,
                    )
            except Exception as e:
                logger.warning("[api_service] QueryProcessor 调用失败: %s，继续使用原始查询", str(e))

        if mentioned_companies and len(mentioned_companies) > 1:
            result = rag_generator.query(
                query=request.query,
                mentioned_companies=mentioned_companies,
                intent=intent,
                extracted_years=extracted_years,
                top_n=request.top_n,
            )
        else:
            company = request.company_name
            if not company and mentioned_companies and len(mentioned_companies) == 1:
                company = mentioned_companies[0]
            result = rag_generator.query(
                query=request.query,
                company_name=company,
                intent=intent,
                extracted_years=extracted_years,
                top_n=request.top_n,
            )
        elapsed = time.time() - start_time
        result["processing_time"] = round(elapsed, 3)
        result["conversation_id"] = conversation_id
        logger.info("[api_service] /api/query 处理完成，耗时: %.2f 秒", elapsed)
        logger.info("[api_service] 答案长度: %d 字符，来源数: %d",
                     len(result.get("answer", "")), len(result.get("sources", [])))
        return result
    except ValueError as e:
        logger.error("[api_service] /api/query 参数错误: %s", str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        logger.error("[api_service] /api/query 文件未找到: %s", str(e))
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("[api_service] /api/query 处理异常: %s", str(e))
        raise HTTPException(status_code=500, detail=f"内部服务错误: {str(e)}")


@app.post("/api/retrieve", response_model=RetrieveResponse, summary="仅检索（不生成）")
async def api_retrieve(request: RetrieveRequest):
    """
    仅检索接口：执行混合检索 + gte-rerank-v2 重排，不生成答案

    - **query**: 查询文本（必填）
    - **company_name**: 限定公司名（可选，不填则检索所有公司）
    - **top_n**: 重排后返回条数（默认5，范围1-20）
    """
    logger.info("=" * 60)
    logger.info("[api_service] 收到 /api/retrieve 请求")
    logger.info("[api_service] 查询: '%s'", request.query)
    logger.info("[api_service] 指定公司: %s", request.company_name or "全部")
    logger.info("[api_service] top_n: %d", request.top_n)

    if rag_generator is None:
        logger.error("[api_service] RAGGenerator 未初始化，无法处理请求")
        raise HTTPException(status_code=503, detail="RAGGenerator 未初始化，服务暂不可用")

    try:
        start_time = time.time()
        retriever = rag_generator._get_retriever()
        results = retriever.search(
            query=request.query,
            company_name=request.company_name,
            top_n=request.top_n,
        )
        elapsed = time.time() - start_time
        logger.info("[api_service] /api/retrieve 处理完成，耗时: %.2f 秒", elapsed)
        logger.info("[api_service] 检索结果数: %d", len(results))

        return {
            "results": results,
            "query": request.query,
            "company_name": request.company_name,
            "total_count": len(results),
        }
    except ValueError as e:
        logger.error("[api_service] /api/retrieve 参数错误: %s", str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        logger.error("[api_service] /api/retrieve 文件未找到: %s", str(e))
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("[api_service] /api/retrieve 处理异常: %s", str(e))
        raise HTTPException(status_code=500, detail=f"内部服务错误: {str(e)}")


@app.get("/api/companies", response_model=CompaniesResponse, summary="获取可用公司列表")
async def api_companies():
    """获取当前向量数据库中所有可用公司的列表"""
    logger.info("[api_service] 收到 /api/companies 请求")

    if rag_generator is None:
        logger.error("[api_service] RAGGenerator 未初始化，无法处理请求")
        raise HTTPException(status_code=503, detail="RAGGenerator 未初始化，服务暂不可用")

    try:
        retriever = rag_generator._get_retriever()
        if not retriever._company_registry:
            retriever._load_company_registry()

        companies_dict = retriever._company_registry.get("companies", {})
        companies = []
        for name, info in companies_dict.items():
            display_name = info.get("display_name", name) if isinstance(info, dict) else name
            companies.append(CompanyInfo(name=name, display_name=display_name))
            logger.info("[api_service]   公司: %s (显示名: %s)", name, display_name)

        logger.info("[api_service] /api/companies 返回 %d 家公司", len(companies))
        return {
            "companies": companies,
            "total_count": len(companies),
        }
    except FileNotFoundError as e:
        logger.error("[api_service] /api/companies 公司注册表未找到: %s", str(e))
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("[api_service] /api/companies 处理异常: %s", str(e))
        raise HTTPException(status_code=500, detail=f"内部服务错误: {str(e)}")


@app.get("/api/health", response_model=HealthResponse, summary="健康检查")
async def api_health():
    """健康检查接口，返回服务状态和基本配置信息"""
    logger.info("[api_service] 收到 /api/health 请求")

    status = "ok" if rag_generator is not None else "not_ready"
    logger.info("[api_service] /api/health 返回状态: %s, RAGGenerator 已加载: %s",
                 status, rag_generator is not None)

    return {
        "status": status,
        "vector_db_dir": str(vector_db_dir),
        "rag_generator_loaded": rag_generator is not None,
    }
