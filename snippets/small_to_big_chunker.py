# -*- coding: utf-8 -*-
# Small-to-Big 文本分块策略 —— 可复用代码片段
# 编码: UTF-8
# 依赖: pip install tiktoken
# 说明: 可直接复制到你的 RAG 项目中使用

"""
Small-to-Big (小到大) 文本分块策略

核心思路:
  - 子块 (Child Chunk, ~150 tokens): 用于 Embedding 向量检索，粒度细，语义精确
  - 父块 (Parent Chunk, ~500 tokens): 用于 LLM 上下文，内容完整，信息丰富

检索流程:
  用户查询 → 子块 Embedding 匹配 → 命中后返回对应父块的完整文本 → LLM 生成答案

参数配置:
  PARENT_CHUNK_SIZE = 500    # 父块最大 token 数
  PARENT_CHUNK_OVERLAP = 100  # 父块间重叠 token 数
  CHILD_CHUNK_SIZE = 150      # 子块最大 token 数
  CHILD_CHUNK_OVERLAP = 30    # 子块间重叠 token 数
"""

import json
from pathlib import Path
from typing import List, Dict, Optional, Callable

import tiktoken


# ============================================================
# 全局配置
# ============================================================

ENCODING = tiktoken.get_encoding("cl100k_base")

PARENT_CHUNK_SIZE = 500      # 父块 token 上限
PARENT_CHUNK_OVERLAP = 100   # 父块间重叠 token
CHILD_CHUNK_SIZE = 150       # 子块 token 上限
CHILD_CHUNK_OVERLAP = 30     # 子块间重叠 token


# ============================================================
# 工具函数
# ============================================================

def count_tokens(text: str) -> int:
    """计算文本的 token 数量"""
    return len(ENCODING.encode(text))


def split_by_paragraphs(text: str) -> List[str]:
    """按空行将文本切分为段落列表"""
    paragraphs = []
    current_lines = []

    for line in text.split("\n"):
        if line.strip() == "":
            if current_lines:
                paragraphs.append("\n".join(current_lines))
                current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        paragraphs.append("\n".join(current_lines))

    return paragraphs


# ============================================================
# 核心: Small-to-Big 分块
# ============================================================

def split_into_child_chunks(
    parent_text: str,
    parent_id: int,
    child_size: int = CHILD_CHUNK_SIZE,
    child_overlap: int = CHILD_CHUNK_OVERLAP,
) -> List[Dict]:
    """
    将父块文本切分为多个子块

    参数:
        parent_text: 父块的完整文本
        parent_id: 父块的唯一 ID
        child_size: 每个子块的最大 token 数
        child_overlap: 相邻子块间的重叠 token 数

    返回:
        子块列表，每个子块包含 id、parent_id、token 数和文本
    """
    paragraphs = split_by_paragraphs(parent_text)

    # 计算每个段落的 token 数
    para_info = []
    for p in paragraphs:
        para_info.append({
            "text": p,
            "tokens": count_tokens(p),
        })

    children = []
    i = 0

    while i < len(para_info):
        child_segs = []
        child_token_count = 0
        j = i

        # 从当前位置开始，累积段落直到达到 child_size
        while j < len(para_info):
            seg = para_info[j]
            if child_token_count + seg["tokens"] > child_size and child_token_count > 0:
                break
            child_segs.append(seg)
            child_token_count += seg["tokens"]
            j += 1

        # 如果第一个段落本身就超过 child_size（兜底）
        if not child_segs:
            child_segs = [para_info[i]]
            child_token_count = para_info[i]["tokens"]
            j = i + 1

        # 拼接子块文本
        child_text = "\n\n".join(s["text"] for s in child_segs)

        children.append({
            "id": f"{parent_id}-{len(children)}",
            "parent_id": parent_id,
            "tokens": count_tokens(child_text),
            "text": child_text,
        })

        # 已经遍历完所有段落
        if j >= len(para_info):
            break

        # 计算下一个切分起点（带重叠）
        overlap_tokens = 0
        next_i = j
        for k in range(j - 1, i, -1):
            if k < len(para_info):
                overlap_tokens += para_info[k]["tokens"]
                next_i = k
                if overlap_tokens >= child_overlap:
                    break

        i = next_i if next_i > i else j

    return children


def split_into_parent_chunks(
    paragraphs: List[str],
    parent_size: int = PARENT_CHUNK_SIZE,
    parent_overlap: int = PARENT_CHUNK_OVERLAP,
    child_size: int = CHILD_CHUNK_SIZE,
    child_overlap: int = CHILD_CHUNK_OVERLAP,
    page_mapper: Optional[Callable] = None,
) -> List[Dict]:
    """
    将段落列表切分为父子块结构

    参数:
        paragraphs: 文本段落列表
        parent_size: 父块最大 token 数
        parent_overlap: 父块间重叠 token 数
        child_size: 子块最大 token 数
        child_overlap: 子块间重叠 token 数
        page_mapper: 可选的行号到页码映射函数

    返回:
        父块列表，每个父块包含子块列表
    """
    parent_chunks = []
    current_paras = []
    current_tokens = 0
    start_line = 1
    current_line = 1

    for para in paragraphs:
        para_tokens = count_tokens(para)
        para_lines = para.count("\n") + 1

        # 当前累积超过上限时，切出一个父块
        if current_tokens + para_tokens > parent_size and current_paras:
            parent_text = "\n\n".join(current_paras)
            parent_id = len(parent_chunks)

            # 生成子块
            children = split_into_child_chunks(
                parent_text, parent_id, child_size, child_overlap
            )

            start_page = page_mapper(start_line) if page_mapper else None
            end_page = page_mapper(current_line - 1) if page_mapper else None

            parent_chunks.append({
                "id": parent_id,
                "text": parent_text,
                "tokens": count_tokens(parent_text),
                "lines": [start_line, current_line - 1],
                "pages": (
                    [start_page, end_page]
                    if start_page and end_page
                    else None
                ),
                "child_chunks": children,
            })

            # 重叠处理: 从当前位置往前找，保留 overlap token 的段落
            overlap_tokens = 0
            for k in range(len(current_paras) - 1, -1, -1):
                t = count_tokens(current_paras[k])
                overlap_tokens += t
                if overlap_tokens >= parent_overlap:
                    current_paras = current_paras[k:]
                    break

            # 重新计算起始行和 token
            if current_paras:
                start_line = current_line - sum(
                    c.count("\n") + 1 for c in current_paras
                )
            current_tokens = sum(count_tokens(c) for c in current_paras)

        # 当前段落加入
        current_paras.append(para)
        current_tokens += para_tokens
        current_line += para_lines

    # 处理最后一个块
    if current_paras:
        parent_text = "\n\n".join(current_paras)
        parent_id = len(parent_chunks)

        children = split_into_child_chunks(
            parent_text, parent_id, child_size, child_overlap
        )

        start_page = page_mapper(start_line) if page_mapper else None
        end_page = page_mapper(current_line - 1) if page_mapper else None

        parent_chunks.append({
            "id": parent_id,
            "text": parent_text,
            "tokens": count_tokens(parent_text),
            "lines": [start_line, current_line - 1],
            "pages": (
                [start_page, end_page]
                if start_page and end_page
                else None
            ),
            "child_chunks": children,
        })

    return parent_chunks


# ============================================================
# Markdown 文件分块入口
# ============================================================

def chunk_markdown_file(
    md_path: Path,
    doc_meta: Optional[Dict] = None,
    parent_size: int = PARENT_CHUNK_SIZE,
    parent_overlap: int = PARENT_CHUNK_OVERLAP,
    child_size: int = CHILD_CHUNK_SIZE,
    child_overlap: int = CHILD_CHUNK_OVERLAP,
    page_mapper: Optional[Callable] = None,
) -> Dict:
    """
    对单个 Markdown 文件进行 Small-to-Big 分块

    参数:
        md_path: Markdown 文件路径
        doc_meta: 文档元信息(如 {sha1, company_name, file_name})
        parent_size: 父块 token 数
        parent_overlap: 父块重叠 token 数
        child_size: 子块 token 数
        child_overlap: 子块重叠 token 数
        page_mapper: 行号→页码映射函数

    返回:
        {metainfo, content: {parent_chunks}}
    """
    text = md_path.read_text(encoding="utf-8")
    paragraphs = split_by_paragraphs(text)

    parent_chunks = split_into_parent_chunks(
        paragraphs,
        parent_size=parent_size,
        parent_overlap=parent_overlap,
        child_size=child_size,
        child_overlap=child_overlap,
        page_mapper=page_mapper,
    )

    # 为每个父块标记来源文件
    source_file = md_path.name.replace(".md", ".pdf")
    for pc in parent_chunks:
        pc["source_file"] = source_file

    return {
        "metainfo": doc_meta or {},
        "content": {"parent_chunks": parent_chunks},
    }


def save_chunk_result(result: Dict, output_path: Path):
    """保存分块结果为 JSON 文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    """
    使用示例:

    from pathlib import Path
    from small_to_big_chunker import chunk_markdown_file, save_chunk_result

    # 读取 Markdown 文件
    md_path = Path("data/markdown/电信2024年度报告.md")

    # 文档元信息
    doc_meta = {
        "sha1": "abc123...",
        "company_name": "中国电信",
        "file_name": "电信2024年度报告.pdf",
    }

    # 执行分块
    result = chunk_markdown_file(
        md_path=md_path,
        doc_meta=doc_meta,
        parent_size=500,      # 父块 500 tokens
        parent_overlap=100,   # 父块重叠 100 tokens
        child_size=150,       # 子块 150 tokens
        child_overlap=30,     # 子块重叠 30 tokens
    )

    # 保存结果
    save_chunk_result(result, Path("data/chunks/电信2024年度报告.json"))

    # 查看统计
    parent_count = len(result["content"]["parent_chunks"])
    child_count = sum(
        len(pc["child_chunks"]) for pc in result["content"]["parent_chunks"]
    )
    print(f"父块数: {parent_count}, 子块数: {child_count}")
    """

    print("Small-to-Big 分块策略代码片段已就绪，可直接 import 使用。")
    print(f"默认配置: 父块 {PARENT_CHUNK_SIZE}t, 子块 {CHILD_CHUNK_SIZE}t")