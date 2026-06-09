# -*- coding: utf-8 -*-
# RAG搭建避坑指南（新手向）
# 编码: UTF-8
# 更新轮次: 第三轮

---

# RAG 搭建避坑指南：新手最容易踩的 12 个坑

> 本文总结了在企业年报 RAG 问答系统搭建过程中遇到的 12 个典型问题，以及 8 条经过实战验证的设计原则。每个坑都包含「现象 → 根因 → 解决方案」的完整链路，适合刚接触 RAG 的开发者避坑参考。

---

## 一、10 个必踩的坑及解决方案

### 坑1：FAISS 索引读写报错 —— 中文路径不兼容

**现象**：FAISS 的 `read_index()` 和 `write_index()` 在使用含中文字符的路径时（如 `企业知识库实战：财报识别/vector_dbs/`）直接报错。

**根因**：FAISS 底层 C++ 实现对 Unicode 路径支持不完整，`fopen()` 无法正确处理中文路径。

**避免方法**：

```python
import tempfile
import shutil
import os

def safe_load_faiss(source_path):
    """FAISS 索引加载（兼容中文路径）"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "index.faiss")
        shutil.copy2(str(source_path), tmp_path)
        return faiss.read_index(tmp_path)

def safe_save_faiss(index, target_path):
    """FAISS 索引保存（兼容中文路径）"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "index.faiss")
        faiss.write_index(index, tmp_path)
        shutil.copy2(tmp_path, str(target_path))
```

> **关键教训**：凡是涉及 C++ 底层的库（FAISS、OpenCV 等），在中文 Windows 环境下都要做好路径兼容处理。

---

### 坑2：LLM 重排评分异常 —— 把文档内容当评分（已修复）

**现象**：LLM 重排返回的分数出现 2025.0、2018.0、48.0、214.0 等明显不合理的值。

**根因**：LLM 在结构化输出时，偶尔会把文档内容中的年份或金额误当作评分字段的值。Prompt 要求返回 `"score": 8`，但 LLM 可能输出了文档中提到的 2025 年或 214 亿元。

**解决方案演进**：
- 初期方案：代码层面对 LLM 输出的分数进行边界钳制（>10 或 <0 设为 0）
- **最终方案**：替换为 gte-rerank-v2 专用重排模型，不再使用 LLM 做重排评分，从根源上消除了此问题

```python
# 原方案：LLM 重排数值需要边界钳制
def safe_parse_rerank_score(content):
    """安全解析 LLM 重排评分，带边界检查"""
    try:
        parsed = json.loads(content)
        score = float(parsed.get("score", 0))
        if score > 10.0 or score < 0.0:
            return 0.0
        return score
    except Exception:
        return 0.0

# 新方案：gte-rerank-v2 返回的 relevance_score(0.0-1.0) 天然在合理范围
score = round(r["relevance_score"] * 10.0, 1)  # 直接映射到 0-10，无需钳制
```

> **关键教训**：结构化输出 != 可靠输出。永远不要信任 LLM 的数值输出，必须做边界钳制。专用模型（如 gte-rerank-v2）在这方面远优于通用 LLM。

---

### 坑3：合并去重时高分块被低分块覆盖

**现象**：同一父块的多个子块在合并去重时，后写入的低分结果覆盖了先写入的高分结果，导致最终排序时该块排名下降。

**根因**：合并逻辑使用了简单的 `merged[pk] = new_item`，没有比较分数。

**避免方法**：**同一 key 去重时，保留分数最高的结果**。

```python
# 错误做法
for r in new_results:
    merged[r["parent_key"]] = r  # 后写入的覆盖先写入的

# 正确做法
for r in new_results:
    pk = r["parent_key"]
    if pk not in merged:
        merged[pk] = r
    else:
        # 保留更高的分数
        if r["score"] > merged[pk]["score"]:
            merged[pk] = r
```

> **关键教训**：任何去重操作都要明确「保留策略」——保留第一个、保留最后一个、还是保留最高分。

---

### 坑4：对比查询遗漏某家公司的数据

**现象**：问「三家运营商 2024 年营收对比」，结果 5 条来源里都没有中国电信的营收数据，但单独查「中国电信 2024 年营收」则能正常查到。

**根因链路**：
```
单一宽泛查询 → 多家合并排序 top_20 → 表格文本 Embedding 弱
→ 电信营收块排不进前 20 → 重排候选中缺失
```

**避免方法**：**多公司对比查询必须拆分为子查询分别检索**。

```python
def search_comparison(query, mentioned_companies):
    """对比查询：按公司拆分子查询分别检索"""
    key_terms = extract_key_terms(query, mentioned_companies)
    all_merged = []

    for company in mentioned_companies:
        # 为每家公司构造聚焦子查询
        sub_query = f"{company} {key_terms}"
        merged = search_single_company(sub_query, company)
        all_merged.extend(merged[:per_company_quota])

    # 合并后统一重排
    return rerank(query, all_merged)
```

> **关键教训**：宽泛查询在多知识库场景中会导致检索精度下降，必须拆分为聚焦子查询。

---

### 坑5：查询改写过度扩展导致检索失败

**现象**：查询改写后，「中芯国际」被扩展为「中芯国际集成电路制造有限公司...」，导致 Embedding 语义偏移，检索结果反而不如原始查询。

**根因**：LLM 的查询改写 Prompt 未约束公司名的处理方式，LLM 倾向于补全完整信息。

**避免方法**：**在 Prompt 中明确约束，保持公司名简称，不过度扩展**。

```
改写原则：
- 保持查询简洁，不要过度扩展
  （如不要将"中芯国际"扩展为"中芯国际集成电路制造有限公司"）
- 只补全缺失的关键信息，不要添加冗余修饰
- 改写后的查询长度不应超过原始查询的 2 倍
```

另外，**检索时使用原始查询，改写结果仅用于意图识别和公司名提取**。

> **关键教训**：查询改写的目标是「精准化」而非「丰富化」。多一个修饰词就多一分语义偏移的风险。

---

### 坑6：Embedding API 2048 token 输入限制

**现象**：部分子块文本超过 DashScope Embedding API 的 2048 token 输入限制，API 调用直接报错。

**根因**：子块虽然是按 150 token 切分的，但某些特殊情况（如整页大表格）可能超出限制。API 拒绝处理超长输入。

**避免方法**：**批量调用前用 tiktoken 截断所有超长文本**。

```python
import tiktoken

ENCODING = tiktoken.get_encoding("cl100k_base")
MAX_INPUT_TOKENS = 2048

def truncate_text_to_tokens(text, max_tokens=MAX_INPUT_TOKENS):
    """截断文本至指定 token 数"""
    tokens = ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return ENCODING.decode(tokens[:max_tokens])

# 在调用 Embedding API 前截断
safe_texts = [truncate_text_to_tokens(t) for t in texts]
embeddings = api.call(model="text-embedding-v1", input=safe_texts)
```

> **关键教训**：调用任何 API 前，先检查输入是否在限制范围内。宁可截断丢失部分信息，也不能让 API 调用失败。

---

### 坑7：Windows 系统环境变量 os.getenv() 读不到

**现象**：已在 Windows 系统中配置了 `DASHSCOPE_API_KEY` 和 `MINERU_API_KEY` 环境变量，但 Python 的 `os.getenv()` 始终返回空。

**根因**：通过 PowerShell `[System.Environment]::SetEnvironmentVariable()` 设置的是注册表级别的永久环境变量（Machine/User Scope），而 `os.getenv()` 只能读取当前进程的环境变量块。重启终端后新进程才会继承注册表中的环境变量。

**避免方法**：**三级优先级获取环境变量——os.getenv → PowerShell 注册表 → .env 文件**。

```python
import os, subprocess, sys

def _read_windows_env_var(name):
    """通过 PowerShell 读取 Windows 注册表环境变量"""
    if sys.platform != "win32":
        return ""
    try:
        for scope in ["User", "Machine"]:
            ps_cmd = f'[System.Environment]::GetEnvironmentVariable("{name}","{scope}")'
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=10
            )
            val = r.stdout.strip()
            if val:
                return val
    except Exception:
        pass
    return ""

def get_api_key():
    """三级优先级获取 API Key"""
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        api_key = _read_windows_env_var("DASHSCOPE_API_KEY")
    if not api_key:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("API Key 未配置")
    return api_key
```

> **关键教训**：Windows 环境下 `os.getenv()` 不可靠，务必配置多层兜底读取机制。

---

### 坑8：PDF 超过 200 页解析失败

**现象**：MinerU VLM API 解析 300+ 页的大型年报 PDF 时报错或超时。

**根因**：MinerU API 单次请求的页面数上限约为 200 页，超过这个限制会触发后端错误。

**避免方法**：**分页解析，每批 150 页（留 50 页余量）**。

```python
BATCH_SIZE = 150
total_pages = get_pdf_page_count(pdf_path)

for start_page in range(0, total_pages, BATCH_SIZE):
    end_page = min(start_page + BATCH_SIZE, total_pages)
    print(f"批次: 第 {start_page+1}-{end_page} 页 / 共 {total_pages} 页")

    result = client.extract(
        pdf_path,
        start_page=start_page + 1,
        end_page=end_page,
        timeout=600,  # 每批给足超时时间
    )
    all_pages.append(result)

# 合并所有批次
combined = "\n\n".join(all_pages)
```

> **关键教训**：API 调用前先了解限制（页面数、token 数、并发数等），用分页/分批/分片策略应对。

---

### 坑9：置信度全是"低"，无法区分检索质量（已优化）

**现象**：所有检索结果的置信度都显示为「低」，即使内容明显准确的也不例外。

**根因**：hybrid 分数经过 min-max 归一化后，大部分值在 0.3-0.6 范围内。原有逻辑要求 hybrid >= 0.6 才为「medium」，导致几乎所有结果都无法达标。

**解决方案演进**：
- 初期方案：以 LLM 重排分数为主要置信度判断依据，hybrid 作为辅助
- **最终方案**：使用 gte-rerank-v2 专用重排模型，relevance_score 天然具有良好区分度，置信度分级更准确

```python
def compute_confidence(scores):
    """置信度计算：rerank 为主，hybrid 为辅"""
    rerank = scores.get("rerank", 0.0)
    hybrid = scores.get("hybrid", 0.0)

    if rerank >= 8.0:
        return "high"       # LLM 确认高度相关
    elif rerank >= 5.0:
        return "medium"     # LLM 确认有一定相关
    elif hybrid >= 0.3:
        return "medium"     # hybrid 尚可
    else:
        return "low"
```

> **关键教训**：归一化后的分数阈值的设定要基于实际数据分布测试，而非拍脑袋定值。

---

### 坑10：保底追加的结果被 sort + top_n 截掉

**现象**：公司覆盖保底逻辑补入了电信的候选，但在最终按 rerank 排序后取 top_5 时，补入的低分候选被排到了末尾，又被截掉了。

**根因**：保底逻辑是在列表末尾追加结果，后续 `sorted(..., reverse=True)[:top_n]` 操作会将低分的补入结果截掉。

**避免方法**：**改为替换策略——替换过度代表公司中最低分的结果**。

```python
# 错误做法：在末尾追加
result.append(best_candidate)
result.sort(key=lambda x: x["rerank"], reverse=True)
return result[:top_n]  # 补入的低分候选被截掉！

# 正确做法：替换最低分
result.sort(key=lambda x: x["rerank"])
result.pop(0)  # 移除全局最低分
result.append(best_candidate)  # 补入保底候选
result.sort(key=lambda x: x["rerank"], reverse=True)
return result[:top_n]
```

> **关键教训**：在已有排序列表中新增/替换元素后，务必验证最终 top_n 截断的结果是否符合预期。

---

### 坑11：对比查询候选截断导致关键数据缺失（第三轮新增）

**现象**：对比查询"三家运营商营收对比"时，中国电信和中国移动的营收数据均未返回，仅中国联通有数据。

**根因链路**：
1. 3家公司各20条子查询结果，合并后共60条
2. 按 hybrid 分数排序后，取 `candidates = all_merged[:HYBRID_TOP_K]`，即前20条
3. 中国电信含营收数字的文档块 hybrid 分数较低（0.12~0.21），排名#10、#16、#20
4. 第20条刚好被截断，导致电信营收块未进入重排候选
5. 即使进入候选，rerank 后只取 top_n=6，低分文档块也被排除

**避免方法**：
1. **增大 per_company**：从 `max(5, HYBRID_TOP_K // N)` 改为 `max(10, HYBRID_TOP_K)`
2. **增大总候选上限**：新增 `comparison_candidates_limit = max(HYBRID_TOP_K, N * per_company)`
3. **修复候选构建逻辑**：`elif len(candidates) < HYBRID_TOP_K` 改为 `< comparison_candidates_limit`
4. **营收数据保底补充**：rerank 后检查每家公司结果是否含营收数据，不含则从全部候选中补充

```python
# 修复前：总候选上限固定为 HYBRID_TOP_K=20
candidates = all_merged[:HYBRID_TOP_K]  # 60条 -> 截断为20条

# 修复后：总候选上限动态计算
per_company = max(10, HYBRID_TOP_K)  # 3家公司时每条至少20条
comparison_candidates_limit = max(HYBRID_TOP_K, len(mentioned_companies) * per_company)
candidates = all_merged[:comparison_candidates_limit]  # 60条 -> 保留60条
```

> **关键教训**：多公司对比查询时，总候选上限必须大于 `N * per_company`，否则子查询结果会被截断，导致关键数据丢失。

---

### 坑12：查询改写忽略对话上下文导致指代消解失败（第三轮新增）

**现象**：用户先问"中国移动2024年营收是多少"，然后追问"那联通呢"，系统无法理解"联通"指"中国联通"，也无法继承"2024年营收"的上下文。

**根因**：查询改写 `_rewrite_query()` 方法未接收对话上下文，改写 Prompt 中缺少历史信息，LLM 无法补全指代。

**避免方法**：**查询改写时传入 conversation_context，在 Prompt 中注入对话历史**。

```python
# 修复前：查询改写忽略上下文
def _rewrite_query(self, query):
    prompt = REWRITE_PROMPT_TEMPLATE.format(query=query)
    # "那联通呢" 改写后仍为 "联通"，丢失公司和年份信息

# 修复后：查询改写结合上下文
def _rewrite_query(self, query, conversation_context=""):
    if conversation_context:
        context_section = f"## 历史对话上下文\n{conversation_context}\n\n请结合以上对话历史..."
    else:
        context_section = "## 历史对话上下文\n（无对话上下文）"
    
    prompt = REWRITE_PROMPT_TEMPLATE.format(
        context_section=context_section,
        query=query
    )
    # "那联通呢" + 历史上下文 -> "中国联通2024年营收"
```

**Prompt 模板改造**：

```python
REWRITE_PROMPT_TEMPLATE = """你是一位财务查询优化专家...

{context_section}

原始查询：{query}

请改写..."""
```

> **关键教训**：多轮对话场景中，查询改写必须结合对话历史，否则指代消解（"那"、"它"、"这家公司"）无法正确完成。

---

## 二、RAG 系统设计原则（10条）

### 原则1：Small-to-Big 是 RAG 的最佳分块策略

- **子块（~150 tokens）用于 Embedding 检索**：粒度细，语义精确
- **父块（~500 tokens）用于 LLM 上下文**：内容完整，信息丰富
- 兼顾了检索精度和上下文质量两个看似矛盾的指标

### 原则2：混合检索（BM25 + 向量）优于单一检索

- 纯向量对表格文本、精确数值的 Embedding 效果差
- BM25 对语义理解弱但关键词匹配强
- 两者融合（各 0.5 权重 + min-max 归一化）效果最佳
- 财报/文档检索场景，BM25 权重不宜低于 0.3

### 原则3：检索结果去重时要保留最高分

- 同一父块的多个子块合并时，取 max(分数) 而非最后一次写入的分数
- 这条原则适用于任何去重操作：合并、去重、聚合

### 原则4：LLM 的结构化输出不可信，必须做边界检查

- 分数、数值、枚举值等 LLM 输出都要做范围校验
- LLM 可能把文档中的年份、金额当做分数
- 需要两重保护：Prompt 约束 + 代码层面钳制

### 原则5：按场景拆分检索策略，不要一条查询走到底

- 对比查询 → 拆分为每个公司的子查询分别检索
- 宽泛查询风险：语义分散导致 Embedding 检索精度下降
- 拆分后的子查询更聚焦，检索命中率更高

### 原则6：多知识库场景必须做覆盖保底

- 公平分配：每家至少 N 个名额进入候选
- 替换策略：缺失的公司替换过度代表公司的低分结果
- 保底重新检索：前两层都失效时用聚焦查询重新检索

### 原则7：查询改写要克制，保持语义简洁

- 不过度扩展公司名（保持简称）
- 只补全缺失的关键信息（年份、指标名）
- 改写结果用于意图识别，检索用原始查询
- 改写后长度不超过原始查询的 2 倍
- **多轮对话时传入 conversation_context，补全指代信息**（第三轮新增）

### 原则8：置信度以 gte-rerank-v2 重排分数为主要判断依据

- hybrid 经过归一化后分数普遍偏低，不利于分类
- gte-rerank-v2 重排的 relevance_score(0.0-1.0) 映射为 0-10 评分，更接近人类对相关性的判断
- 建议：rerank >= 8 → high，>= 5 → medium，< 5 → low/hybrid 辅助

### 原则9：对比查询候选数量必须充足（第三轮新增）

- `per_company` 不能过小，建议 `max(10, HYBRID_TOP_K)`
- 总候选上限必须大于 `N * per_company`，避免关键数据被截断
- 重排后检查每家公司结果是否包含目标数据（如营收数据），不含则补充

### 原则10：检索日志必须包含内容预览（第三轮新增）

- 每条检索结果打印内容摘要（公司名、来源、分数、文本前80字符）
- 方便快速定位某家公司数据缺失的原因
- 营收数据保底补充时打印补充日志，便于追踪

---

## 三、避坑速查表

| 坑号 | 一句话总结 | 必查项 |
|------|-----------|--------|
| 坑1 | FAISS 中文路径报错 | 所有 C++ 底层库的路径处理 |
| 坑2 | LLM 把文档年份当评分 | 所有 LLM 数值输出的边界检查 |
| 坑3 | 合并去重高分被覆盖 | 所有去重操作的保留策略 |
| 坑4 | 对比查询漏公司数据 | 多公司场景必须拆分子查询 |
| 坑5 | 查询改写过度扩展 | 改写 Prompt 约束 + 用原查询检索 |
| 坑6 | Embedding API 超 token 限制 | API 调用前的输入截断 |
| 坑7 | Windows os.getenv() 空值 | 多层兜底读取机制 |
| 坑8 | PDF >200 页解析失败 | API 限制的分布/分片策略 |
| 坑9 | 置信度全是「低」 | 基于实际数据分布设阈值 |
| 坑10 | 保底追加被截掉 | 排序后 top_n 截断验证 |
| 坑11 | 对比查询候选截断 | 总候选上限必须大于 N * per_company |
| 坑12 | 查询改写忽略对话上下文 | 多轮对话必须传入 conversation_context |

---

> 这 12 个坑大多是「事后看来很简单，但当时排查了半天」的类型。RAG 系统搭建是一个「细节决定成败」的过程，每个环节都可能成为瓶颈。希望这份指南能让你少走弯路。

---

**第二轮 模型升级更新**: 本指南撰写时的 LLM 逐条重排方案已替换为 gte-rerank-v2 批量重排，坑2（LLM 重排评分异常）和坑9（置信度全是低）的问题在专用重排模型下已大幅缓解。Embedding 已升级为 text-embedding-v3 (1024维)，生成模型升级为 qwen-max。新增: 混合检索权重自适应、BM25 词典外部化、专用 Prompt、api_service.py 集成 QueryProcessor。详见 `openspec/changes/model-upgrade/` 目录下的 SDD 文档。

**第二轮 质量与健壮性增强**: 新增代码去重 (src/utils.py 公共工具函数)、API 超时控制、对话记忆 (ConversationManager 多轮对话)、BM25 财经自定义词典 (27个术语)、表格文本预处理。详见 `openspec/changes/quality-robustness-enhancement/` 目录下的 SDD 文档。

**第三轮 对比查询数据覆盖修复**: 新增对比查询候选数量优化（per_company 增大、comparison_candidates_limit 总候选上限）、营收数据保底补充（_ensure_numeric_data_coverage）、检索上下文片段日志、查询改写支持对话上下文（REWRITE_PROMPT_TEMPLATE 新增 {context_section}）、Streamlit 对话历史同步。详见 `openspec/changes/quality-robustness-enhancement/` 目录下的 SDD 文档。