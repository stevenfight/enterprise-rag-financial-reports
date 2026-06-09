# -*- coding: utf-8 -*-
"""
企业知识库智能问答系统 - Streamlit Web 界面

运行方式: streamlit run app_streamlit.py
"""

import json
import logging
import sys
import time
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root / "src"))

from retrieval import RAGGenerator, HybridRetriever, COMPANY_ABBREV_MAP
from query_processor import QueryProcessor
from conversation import ConversationManager

logger = logging.getLogger("streamlit_app")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(_handler)

st.set_page_config(
    page_title="企业知识库智能问答",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

VECTOR_DB_DIR = project_root / "data" / "stock_data" / "databases" / "vector_dbs"

INTENT_LABELS = {
    "financial_data": ("财务数据", "💰"),
    "business_analysis": ("业务分析", "📊"),
    "comparison": ("对比分析", "⚖️"),
    "trend": ("趋势预测", "📈"),
    "general": ("通用问答", "💬"),
    "out_of_domain": ("域外问题", "🚫"),
}

CONFIDENCE_STYLES = {
    "high": ("高", "🟢"),
    "medium": ("中", "🟡"),
    "low": ("低", "🔴"),
}


def init_session_state():
    if "rag_generator" not in st.session_state:
        st.session_state.rag_generator = None
    if "query_processor" not in st.session_state:
        st.session_state.query_processor = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "conversation_manager" not in st.session_state:
        st.session_state.conversation_manager = ConversationManager()
    if "initialized" not in st.session_state:
        st.session_state.initialized = False


def load_components():
    if st.session_state.initialized:
        return True

    with st.spinner("正在加载模型和索引，请稍候..."):
        try:
            st.session_state.rag_generator = RAGGenerator(str(VECTOR_DB_DIR))
            st.session_state.query_processor = QueryProcessor()
            st.session_state.initialized = True
            return True
        except Exception as e:
            st.error(f"初始化失败: {str(e)}")
            return False


def get_companies():
    if not st.session_state.rag_generator:
        return []
    try:
        retriever = st.session_state.rag_generator._get_retriever()
        if not retriever._company_registry:
            retriever._load_company_registry()
        return list(retriever._company_registry.get("companies", {}).keys())
    except Exception:
        return []


def render_sidebar():
    with st.sidebar:
        st.markdown("## 📋 系统设置")

        companies = get_companies()
        selected_company = st.selectbox(
            "选择公司",
            options=["全部公司"] + companies,
            index=0,
            help="限定检索范围，选择'全部公司'将检索所有公司数据",
        )

        company_name = None if selected_company == "全部公司" else selected_company

        top_n = st.slider(
            "检索返回条数",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            help="重排后返回的文档片段数量",
        )

        enable_rewrite = st.checkbox(
            "启用意图识别与查询改写",
            value=True,
            help="使用思维链模式对查询进行意图识别和改写，提升检索精度",
        )

        st.markdown("---")
        st.markdown("### 📊 系统状态")

        if st.session_state.initialized:
            st.success("系统已就绪")
            if companies:
                st.info(f"已加载 {len(companies)} 家公司索引")
                for c in companies:
                    st.markdown(f"- {c}")
        else:
            st.warning("系统未初始化")

        st.markdown("---")
        st.markdown("### 💡 示例问题")
        examples = [
            "中芯国际2024年营收情况",
            "中国电信的5G业务发展如何",
            "中国移动和中国联通的营收对比",
            "中芯国际的产能利用率趋势",
            "中国联通的云计算业务收入",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                st.session_state.example_query = ex

        st.markdown("---")
        if st.button("清空对话历史", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        st.markdown("---")
        st.markdown("### 🗣️ 对话管理")
        turn_count = len(st.session_state.conversation_manager.messages) // 2
        st.info(f"当前对话轮数: {turn_count}")

        if st.button("新对话", use_container_width=True, type="primary"):
            st.session_state.conversation_manager.clear()
            st.session_state.chat_history = []
            st.rerun()

        return company_name, top_n, enable_rewrite


def render_chat_history():
    for item in st.session_state.chat_history:
        role = item["role"]
        if role == "user":
            with st.chat_message("user"):
                st.markdown(item["content"])
        elif role == "assistant":
            with st.chat_message("assistant"):
                render_answer(item)


def render_answer(item):
    answer = item.get("answer", "")
    sources = item.get("sources", [])
    query_info = item.get("query_info", None)

    if query_info:
        with st.expander("🔍 查询分析", expanded=False):
            intent = query_info.get("intent", "general")
            intent_conf = query_info.get("intent_confidence", 0)
            rewritten = query_info.get("rewritten_query", "")
            sub_queries = query_info.get("sub_queries", [])
            extracted_companies = query_info.get("extracted_companies", [])
            extracted_years = query_info.get("extracted_years", [])
            cot = query_info.get("cot_reasoning", "")

            intent_label, intent_icon = INTENT_LABELS.get(intent, ("未知", "❓"))

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("意图分类", f"{intent_icon} {intent_label}")
            with col2:
                st.metric("分类置信度", f"{intent_conf:.0%}")
            with col3:
                st.metric("子问题数", len(sub_queries))

            if rewritten:
                st.markdown(f"**改写后查询:** {rewritten}")
            if sub_queries:
                st.markdown("**拆解子问题:**")
                for sq in sub_queries:
                    st.markdown(f"  - {sq}")
            if extracted_companies:
                st.markdown(f"**识别公司:** {', '.join(extracted_companies)}")
            if extracted_years:
                st.markdown(f"**识别年份:** {', '.join(extracted_years)}")
            if cot:
                st.markdown("**思维链推理:**")
                st.text(cot)

    st.markdown(answer)

    if sources:
        with st.expander(f"📎 来源信息（{len(sources)} 条）", expanded=False):
            for s in sources:
                idx = s.get("index", 0)
                source_file = s.get("source_file", "未知")
                pages = s.get("pages", [])
                company = s.get("company_name", "未知")
                scores = s.get("scores", {})
                confidence = scores.get("confidence", "unknown")

                conf_label, conf_icon = CONFIDENCE_STYLES.get(confidence, ("未知", "❓"))

                pages_str = ""
                if pages:
                    if len(pages) >= 2:
                        pages_str = f"第{pages[0]}-{pages[-1]}页"
                    else:
                        pages_str = f"第{pages[0]}页"

                header = f"**[来源{idx}]** {conf_icon} {company} | {source_file}"
                if pages_str:
                    header += f" | {pages_str}"
                header += f" | 置信度: {conf_label}"

                st.markdown(header)

                detail_cols = st.columns(4)
                with detail_cols[0]:
                    st.caption(f"Hybrid: {scores.get('hybrid', 0):.4f}")
                with detail_cols[1]:
                    st.caption(f"Rerank: {scores.get('rerank', 0):.1f}")
                with detail_cols[2]:
                    if "vector" in scores:
                        st.caption(f"Vector: {scores.get('vector', 0):.4f}")
                with detail_cols[3]:
                    if "bm25" in scores:
                        st.caption(f"BM25: {scores.get('bm25', 0):.4f}")



def main():
    init_session_state()

    if not load_components():
        st.stop()

    company_name, top_n, enable_rewrite = render_sidebar()

    st.markdown("# 📋 企业知识库智能问答系统")
    st.markdown("基于 RAG 技术的企业年报智能问答，支持混合检索 + gte-rerank-v2 重排 + 意图识别")

    render_chat_history()

    example_query = st.session_state.pop("example_query", None)

    if prompt := st.chat_input("请输入您的问题...") or example_query:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.session_state.conversation_manager.add_message("user", prompt)

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            query_info = None
            search_query = prompt
            actual_company = company_name

            if enable_rewrite:
                with st.status("🔍 正在进行意图识别与查询改写...", expanded=False) as status:
                    try:
                        t0 = time.time()
                        conversation_context = st.session_state.conversation_manager.get_context_string(max_turns=3)
                        query_info = st.session_state.query_processor.process(prompt, conversation_context)
                        elapsed = time.time() - t0
                        status.update(label=f"意图识别完成 ({elapsed:.1f}s)", state="complete")

                        if query_info.get("should_reject"):
                            logger.info("[Streamlit] 域外/低置信度问题拦截，跳过检索")
                            default_reply = query_info.get("default_reply", "无法回答该问题")
                            result = {
                                "answer": default_reply,
                                "sources": [],
                                "query": prompt,
                                "company_name": None,
                                "retrieved_count": 0,
                            }
                            result["query_info"] = query_info
                            render_answer(result)
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "answer": default_reply,
                                "sources": [],
                                "query_info": query_info,
                            })
                            st.session_state.conversation_manager.add_message("assistant", default_reply)
                            return

                        # 使用改写后的查询进行检索
                        # 注意：对比查询不使用改写查询，因为 _search_comparison 会自动拆分子查询，
                        # 改写查询会导致子查询中出现重复关键词
                        if (query_info.get("rewritten_query")
                                and query_info["rewritten_query"] != prompt
                                and query_info.get("intent") != "comparison"):
                            search_query = query_info["rewritten_query"]
                            logger.info("[Streamlit] 使用改写查询进行检索: '%s' (原始: '%s')", search_query, prompt)
                        else:
                            search_query = prompt
                            if query_info.get("intent") == "comparison":
                                logger.info("[Streamlit] 对比查询使用原始查询进行检索（改写查询仅用于提取实体）")

                        if not actual_company and query_info.get("extracted_companies"):
                            extracted = query_info["extracted_companies"]
                            available = get_companies()
                            matched = []
                            for ec in extracted:
                                for ac in available:
                                    if ec in ac or ac in ec:
                                        matched.append(ac)
                                        break
                            if len(matched) == 1:
                                actual_company = matched[0]
                            elif len(matched) > 1:
                                actual_company = None

                    except Exception as e:
                        status.update(label=f"意图识别失败: {str(e)}", state="error")
                        query_info = None

            mentioned_companies = None
            available = get_companies()
            if query_info and query_info.get("extracted_companies"):
                mentioned_companies = []
                for ec in query_info["extracted_companies"]:
                    for ac in available:
                        if ec in ac or ac in ec:
                            if ac not in mentioned_companies:
                                mentioned_companies.append(ac)
                            break
            else:
                mentioned_companies = []
            for ac in available:
                if ac not in mentioned_companies and ac in prompt:
                    mentioned_companies.append(ac)
                    logger.info("[Streamlit] 从原始查询补充检测到公司: %s", ac)
            for ac in available:
                if ac not in mentioned_companies:
                    for abbr in COMPANY_ABBREV_MAP.get(ac, []):
                        if abbr in prompt:
                            mentioned_companies.append(ac)
                            logger.info("[Streamlit] 从简称补充检测到公司: %s (简称: %s)", ac, abbr)
                            break
            if not mentioned_companies:
                mentioned_companies = None
            logger.info("[Streamlit] mentioned_companies 最终列表: %s", mentioned_companies)

            with st.status("🔎 正在检索与生成答案...", expanded=False) as status:
                try:
                    t0 = time.time()
                    query_intent = query_info.get("intent") if query_info else None
                    st.session_state.rag_generator.conversation_manager = st.session_state.conversation_manager
                    result = st.session_state.rag_generator.query(
                        query=search_query,
                        company_name=actual_company,
                        top_n=top_n,
                        mentioned_companies=mentioned_companies,
                        intent=query_intent,
                        extracted_years=query_info.get("extracted_years") if query_info else None,
                    )
                    elapsed = time.time() - t0
                    status.update(label=f"答案生成完成 ({elapsed:.1f}s)", state="complete")
                except Exception as e:
                    status.update(label=f"生成失败: {str(e)}", state="error")
                    result = {
                        "answer": f"抱歉，生成答案时出现错误: {str(e)}",
                        "sources": [],
                        "query": search_query,
                        "company_name": actual_company,
                        "retrieved_count": 0,
                    }

            result["query_info"] = query_info
            render_answer(result)

        st.session_state.chat_history.append({
            "role": "assistant",
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "query_info": query_info,
        })
        # 同步写入对话管理器（截断过长回答，保留关键信息）
        answer_summary = result.get("answer", "")
        if len(answer_summary) > 200:
            answer_summary = answer_summary[:200] + "..."
        st.session_state.conversation_manager.add_message("assistant", answer_summary)


if __name__ == "__main__":
    main()
