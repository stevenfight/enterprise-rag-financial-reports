# -*- coding: utf-8 -*-
# 项目问题记录文档
# 编码: UTF-8
# 更新轮次: 第一轮

# ============================================================
# 项目名称: 企业知识库智能问答系统 (基于 RAG 技术)
# ============================================================

## 版本记录

| 版本 | 轮次 | 说明 |
|------|------|------|
| v1.0 | 第一轮 | 初始版本，记录项目开发过程中的所有 Bug 及解决方案 |

---

## 一、已解决的问题

### BUG-001: MinerU API 404 错误

- **现象**: 调用 MinerU VLM API 解析 PDF 时返回 404
- **原因**: 原始 API 接口已下线，需改用 mineru-open-sdk Python 包
- **解决**: 改用 mineru-open-sdk 包进行 PDF 转 Markdown
- **涉及文件**: src/pdf_mineru.py

### BUG-002: Windows 系统环境变量读取失败

- **现象**: 已配置 MINERU_API_KEY 和 DASHSCOPE_API_KEY 系统环境变量，但 os.getenv() 读取不到
- **原因**: Windows 系统环境变量通过 PowerShell .NET 方式设置后，当前终端会话不会立即生效，os.getenv() 只能读取当前进程环境变量
- **解决**: 增加 _read_windows_env_var() 函数，通过 PowerShell 调用 [System.Environment]::GetEnvironmentVariable() 读取 User 和 Machine 两个作用域的环境变量
- **涉及文件**: src/pdf_mineru.py, src/retrieval.py, src/query_processor.py

### BUG-003: PDF 超过 200 页解析失败

- **现象**: MinerU API 对单次请求的页面数有限制（约 200 页），大型年报（300+ 页）解析失败
- **原因**: MinerU API 单次请求页面数上限约 200 页
- **解决**: 分页解析，每批 150 页，解析后合并结果
- **涉及文件**: src/pdf_mineru.py

### BUG-004: subset.csv company_name 解析错误

- **现象**: 从 subset.csv 解析公司名时格式不一致，导致公司名与向量数据库目录名不匹配
- **原因**: CSV 文件中公司名格式不统一（全称/简称混用）
- **解决**: 增加 Markdown 内容回退 + 简称映射逻辑，优先从 PDF 内容中提取公司名
- **涉及文件**: src/text_splitter.py

### BUG-005: DashScope Embedding 2048 token 输入限制

- **现象**: 部分子块文本超过 2048 token，导致 Embedding API 调用失败
- **原因**: DashScope text-embedding-v1 模型输入上限 2048 token
- **解决**: 增加 truncate_text_to_tokens() 函数，使用 tiktoken 编码截断超长文本
- **涉及文件**: src/retrieval.py, src/ingestion.py

### BUG-006: FAISS 中文路径写入/读取失败

- **现象**: FAISS 的 read_index() 和 write_index() 不支持含中文字符的路径（如 "企业知识库实战：财报识别"）
- **原因**: FAISS 底层 C++ 实现对 Unicode 路径支持不完整
- **解决**: 使用 tempfile 创建临时英文路径，写入/读取后通过 shutil.copy2 复制到目标路径
- **涉及文件**: src/ingestion.py, src/retrieval.py

### BUG-007: Streamlit 首次运行等待 email 输入

- **现象**: 首次运行 streamlit run 时弹出邮箱输入提示，阻塞启动
- **原因**: Streamlit 首次运行需要配置 credentials
- **解决**: 通过 echo "" 管道输入 + 预先配置 ~/.streamlit/credentials.toml
- **涉及文件**: 无（运行时配置）

### BUG-008: 置信度全部为"低"

- **现象**: 所有检索结果的置信度都显示为"低"
- **原因**: hybrid 分数经 min-max 归一化后，大部分值在 0.3-0.6 之间，原逻辑要求 hybrid >= 0.6 才为 medium，几乎到不了
- **解决**: 改为主要依据 rerank 分数判断置信度：rerank >= 8.0 → high, rerank >= 5.0 → medium, hybrid >= 0.3 → medium, 否则 → low
- **涉及文件**: src/retrieval.py

### BUG-009: 查询改写过度扩展公司名

- **现象**: "中芯国际"被扩展为"中芯国际集成电路制造有限公司..."，导致语义偏移，检索结果变差
- **原因**: LLM 查询改写 Prompt 未约束公司名处理方式
- **解决**: 修改查询改写 Prompt，增加约束：保持查询简洁，不要过度扩展公司名简称
- **涉及文件**: src/query_processor.py

### BUG-010: Streamlit 使用改写后查询检索导致结果偏移

- **现象**: 使用改写后的查询（如"中芯国际集成电路制造有限公司 2024年营业收入"）检索，结果不如原始查询
- **原因**: 改写后查询语义偏移，向量检索和 BM25 检索都不如原始查询精准
- **解决**: Streamlit 界面中使用原始查询（search_query = prompt）进行检索，改写结果仅用于意图识别和公司名提取
- **涉及文件**: app_streamlit.py

### BUG-011: 对比查询只匹配第一个公司

- **现象**: 三家对比查询时，actual_company 只匹配到第一个公司，导致只检索该公司的数据
- **原因**: 多公司匹配时，actual_company 应设为 None（搜索全部公司），但原逻辑只取第一个匹配
- **解决**: 当匹配到多个公司时，actual_company 设为 None，通过 mentioned_companies 限定检索范围
- **涉及文件**: app_streamlit.py

### BUG-012: 单家公司霸占 top_k 名额

- **现象**: 对比查询时，中国移动的多个块占据 top_k 大部分名额，其他公司数据无法进入候选
- **原因**: 混合融合后按 hybrid 分数排序取 top_k，无公司公平分配机制
- **解决**: 增加多公司公平分配逻辑：每家公司至少分配 max(5, HYBRID_TOP_K // 公司数) 个名额
- **涉及文件**: src/retrieval.py

### BUG-013: 合并去重分数覆盖 Bug

- **现象**: 同一 parent_key 的多个子块合并时，后写入的分数覆盖先写入的分数，导致高分被低分覆盖。例如联通 ::37 的 vector 分从 0.7293 被覆盖为 0.5794
- **原因**: _merge_results() 中合并逻辑直接覆盖，未比较新旧分数
- **解决**: 修改合并逻辑，对同一 parent_key 保留最高分数（vector 和 bm25 分别取最高）
- **涉及文件**: src/retrieval.py

### BUG-014: LLM 重排分数异常（年份/金额被当评分）

- **现象**: LLM 重排返回分数为 2025.0、214.0、2018.0 等异常值
- **原因**: LLM 将文档中的年份或金额数字误当作评分输出
- **解决**: 增加分数范围钳制：> 10.0 或 < 0.0 时设为 0.0
- **涉及文件**: src/retrieval.py

### BUG-015: 电信营收块向量检索未命中

- **现象**: 三家对比查询时，中国电信的营收数据块在向量检索 top 30 中未出现
- **原因**: 向量 Embedding 对表格文本的语义理解不足，营收块向量相似度低
- **解决**: 增大 top_k（20→30）+ BM25 查询扩展（"营收"→"营收 营业收入 收入"）
- **涉及文件**: src/retrieval.py

### BUG-016: _ensure_company_coverage 用 company_set 而非 mentioned_companies

- **现象**: 保底逻辑为未提及的公司（如中芯国际）补入结果，浪费名额
- **原因**: coverage_set 使用 company_set（所有检索到的公司）而非 mentioned_companies（用户提及的公司）
- **解决**: 改为 coverage_set = mentioned_companies if provided else company_set
- **涉及文件**: src/retrieval.py

### BUG-017: GBK 编码错误

- **现象**: 命令行 print 输出含 emoji 或特殊字符时报 GBK 编码错误
- **原因**: Windows 命令行默认 GBK 编码，无法显示 emoji 等字符
- **解决**: 设置 PYTHONUNBUFFERED=1 + flush=True；Streamlit 不受影响
- **涉及文件**: 运行时配置

### BUG-018: Streamlit 三家对比查询缺失中国电信数据

- **现象**: 命令行测试三家对比查询结果正确（电信 rerank=8.0），但 Streamlit 界面 5 个来源中没有电信
- **原因**: 两个 Bug 叠加：(1) mentioned_companies 完全依赖 LLM 提取，LLM 可能漏提取"中国电信"，导致检索时跳过电信索引；(2) _ensure_company_coverage 保底逻辑追加后排序截断，补入的低分结果又被去掉
- **解决**: (1) 增加原始查询关键词扫描兜底 + 简称映射（ABBREV_MAP），即使 LLM 漏提取也能从查询文本中补上；(2) 改为替换策略——移除过度代表公司中最低分的结果，替换为缺失公司的最佳候选
- **涉及文件**: app_streamlit.py, src/retrieval.py

### BUG-019: 对比查询电信营收块不在候选列表中

- **现象**: 电信数据出现在 5 个来源中但 rerank=3.0，内容是"营业收入业务构成分类"而非营收金额；电信真正的营收数据块（含 5,236 亿元）完全不在 LLM 重排的 18 个候选中
- **原因**: 单一宽泛查询"三家营收对比"对每家公司的检索精度不足。电信营收数据以表格形式呈现，向量 Embedding 对表格文本语义理解弱，BM25 竞争不过其他"营业收入"相关但非营收金额的块。每家只有 7 个名额，电信营收块排不进前 7
- **解决**: 实现对比查询拆分子查询检索：当 intent=="comparison" 且涉及多家公司时，将查询拆分为每家公司的独立子查询（如"中国电信 2024年 营收 对比"），分别检索每家公司索引后合并重排。同时增强 _ensure_company_coverage 为保底重新检索：当缺失公司在候选中 rerank < 5.0 时，用聚焦查询重新检索该公司
- **涉及文件**: src/retrieval.py, app_streamlit.py

### BUG-020: _build_comparison_prompt 中文引号语法错误

- **现象**: Streamlit 启动报 SyntaxError: invalid syntax，指向 _build_comparison_prompt 中的字符串
- **原因**: Prompt 中使用了中文引号 "该公司的数据未在检索结果中找到"，与 Python 字符串定界符 " 冲突
- **解决**: 将中文引号替换为日式引号 「该公司的数据未在检索结果中找到」
- **涉及文件**: src/retrieval.py

---

## 二、潜在问题与改进建议（Review 发现）

### ISSUE-001: api_service.py 未传递 intent/mentioned_companies 参数

- **严重程度**: 中
- **文件**: src/api_service.py
- **现状**: api_query() 调用 rag_generator.query() 时只传递了 query、company_name、top_n，未传递 intent 和 mentioned_companies
- **影响**: 通过 API 接口查询时，对比查询不会走拆分子查询逻辑，仍使用旧的单一查询检索方式，可能遗漏公司数据
- **建议**: 在 QueryRequest 模型中增加 intent 和 mentioned_companies 可选字段，传递到 rag_generator.query()

### ISSUE-002: api_service.py 未集成 QueryProcessor

- **严重程度**: 中
- **文件**: src/api_service.py
- **现状**: API 接口没有集成意图识别和查询改写功能，所有查询都直接走检索
- **影响**: 通过 API 查询时无法拦截域外问题，无法利用意图识别优化检索策略
- **建议**: 在 API 服务中集成 QueryProcessor，对查询先做意图识别再检索

### ISSUE-003: LLM 重排逐条调用效率低

- **严重程度**: 中
- **文件**: src/retrieval.py (_llm_rerank 方法)
- **现状**: 对每个候选片段单独调用一次 LLM（18 个候选 = 18 次 API 调用），每次间隔 0.3 秒，总耗时约 30-60 秒
- **影响**: 对比查询响应慢，用户体验差
- **建议**: (1) 改为批量重排：将多个片段放入一次 Prompt 中让 LLM 批量评分；(2) 或使用 DashScope 的专用重排模型（如 gte-rerank）

### ISSUE-004: _llm_rerank 返回值类型不一致

- **严重程度**: 低
- **文件**: src/retrieval.py (_llm_rerank 方法)
- **现状**: 候选列表为空时返回 []（列表），非空时返回 (top_results, scored_candidates)（元组）
- **影响**: 调用方需要判断返回类型，容易出错
- **建议**: 统一返回元组格式，空列表时返回 ([], [])

### ISSUE-005: BM25 查询扩展词典硬编码

- **严重程度**: 低
- **文件**: src/retrieval.py (BM25Retriever._expand_query)
- **现状**: 查询扩展词典硬编码在代码中，新增领域词汇需修改代码
- **影响**: 扩展性差
- **建议**: 将扩展词典移到配置文件或公司注册表中，支持动态扩展

### ISSUE-006: COMPANY_ABBREV_MAP 在两处重复定义

- **严重程度**: 低
- **文件**: src/retrieval.py (COMPANY_ABBREV_MAP), app_streamlit.py (ABBREV_MAP)
- **现状**: 公司简称映射在 retrieval.py 和 app_streamlit.py 中各有一份，内容相同但命名不同
- **影响**: 新增公司时需同时修改两处，容易遗漏
- **建议**: 统一使用 retrieval.py 中的 COMPANY_ABBREV_MAP，app_streamlit.py 从 retrieval 模块导入

### ISSUE-007: RAGGenerator 每次请求都创建新的 HybridRetriever

- **严重程度**: 低
- **文件**: src/retrieval.py (RAGGenerator._get_retriever)
- **现状**: _get_retriever() 在 _retriever 为 None 时创建新实例，但 Streamlit 每次对话可能重新创建 RAGGenerator（session_state 丢失时），导致检索器缓存（_vector_retrievers, _bm25_retrievers）丢失
- **影响**: 首次查询慢（需重新加载 FAISS 索引和 BM25 索引）
- **建议**: 考虑使用 @st.cache_resource 缓存 RAGGenerator 实例

### ISSUE-008: _ensure_company_coverage 保底重新检索可能无限递归

- **严重程度**: 低（理论上）
- **文件**: src/retrieval.py
- **现状**: _ensure_company_coverage 调用 _search_single_company → _merge_results，而 _search_single_company 本身不会触发 _ensure_company_coverage，所以不会递归。但如果未来代码变更，可能引入递归风险
- **影响**: 潜在的无限递归导致栈溢出
- **建议**: 在 _ensure_company_coverage 中增加递归保护标志，或明确文档说明调用链

### ISSUE-009: LLM 重排分数解析鲁棒性不足

- **严重程度**: 中
- **文件**: src/retrieval.py (_llm_rerank 方法)
- **现状**: LLM 返回的 JSON 中 score 字段解析失败时，使用正则提取数字，可能提取到文档中的金额/年份数字作为评分（如 48.0、2025.0）
- **影响**: 异常评分被钳制为 0.0 后，相关文档被误判为无关
- **建议**: (1) 在 Prompt 中更强调"score 必须是 1-10 的整数"；(2) 正则提取时增加范围过滤，只接受 1-10 的数字

### ISSUE-010: 对比查询子查询未利用查询改写结果

- **严重程度**: 低
- **文件**: src/retrieval.py (_search_comparison)
- **现状**: 对比查询拆分子查询时，使用 _extract_key_terms 从原始查询提取关键词，未利用 QueryProcessor 的改写结果（如 extracted_years）
- **影响**: 子查询可能缺少年份等关键信息，例如子查询为"中国电信 营收 对比"而非"中国电信 2024年 营业收入"
- **建议**: 将 QueryProcessor 的改写结果（rewritten_query、extracted_years）传递到 _search_comparison，用于构建更精准的子查询

### ISSUE-011: Streamlit 多次初始化 RAGGenerator

- **严重程度**: 低
- **文件**: app_streamlit.py
- **现状**: 日志显示 RAGGenerator 被初始化了 3 次（21:03:59、21:04:18、21:04:58），可能是 Streamlit 的 session_state 机制导致
- **影响**: 资源浪费，初始化耗时
- **建议**: 使用 @st.cache_resource 装饰器缓存 RAGGenerator 和 QueryProcessor 实例

---

## 三、待验证问题

### PENDING-001: 对比查询拆分子查询后效果验证

- **状态**: 已实现，待用户验证
- **描述**: 实现了对比查询拆分子查询检索 + 保底重新检索 + 对比分析 Prompt，需验证三家运营商营收对比查询是否正确展示所有公司数据
- **验证方法**: 在 Streamlit 界面输入"中国移动和中国联通和中国电信2024年的营收对比"，检查 5 个来源是否包含三家公司的营收数据

---

## 四、变更记录

| 轮次 | 变更内容 | 涉及文件 |
|------|----------|----------|
| 第一轮 | 增加 COMPANY_ABBREV_MAP 常量 | src/retrieval.py |
| 第一轮 | 增加 _extract_key_terms / _search_single_company / _search_comparison 方法 | src/retrieval.py |
| 第一轮 | search() 增加 intent 参数和对比查询分支 | src/retrieval.py |
| 第一轮 | _ensure_company_coverage 增加保底重新检索能力 | src/retrieval.py |
| 第一轮 | _ensure_company_coverage 改为替换策略（非追加截断） | src/retrieval.py |
| 第一轮 | 常规搜索路径传递 key_terms 给 _ensure_company_coverage | src/retrieval.py |
| 第一轮 | RAGGenerator 增加 _build_comparison_prompt 和 intent 参数 | src/retrieval.py |
| 第一轮 | mentioned_companies 增加原始查询关键词扫描兜底 + 简称映射 | app_streamlit.py |
| 第一轮 | 传递 intent 到 rag_generator.query() | app_streamlit.py |
| 第一轮 | 增加 logger 配置 | app_streamlit.py |
| 第一轮 | 修复 _build_comparison_prompt 中文引号语法错误 | src/retrieval.py |
| 第二轮 | Embedding 模型升级: text-embedding-v1(1536维) -> text-embedding-v3(1024维) | src/retrieval.py, src/ingestion.py |
| 第二轮 | BATCH_SIZE 从 25 改为 10 (v3 API 批量上限为10) | src/retrieval.py, src/ingestion.py |
| 第二轮 | 重排模型替换: qwen-plus 逐条调用 -> gte-rerank-v2 批量调用 | src/retrieval.py |
| 第二轮 | 新增 _gte_rerank 方法 (批量重排) | src/retrieval.py |
| 第二轮 | 新增 _fallback_rerank 方法 (hybrid 分数回退排序) | src/retrieval.py |
| 第二轮 | 重写 _llm_rerank: 优先 gte-rerank-v2, 失败回退 hybrid 排序 | src/retrieval.py |
| 第二轮 | 修复 ISSUE-004: _llm_rerank 空候选列表统一返回 ([], []) | src/retrieval.py |
| 第二轮 | 生成模型升级: qwen-plus -> qwen-max | src/retrieval.py |
| 第二轮 | 重建所有公司 FAISS 索引 (v3 1024维) | src/ingestion.py |
| 第二轮 | 混合检索权重自适应: INTENT_WEIGHTS 根据 intent 动态调整 BM25/VECTOR 权重 | src/retrieval.py |
| 第二轮 | BM25 查询扩展词典外部化: config/bm25_expansions.json (18个领域术语) | src/retrieval.py, config/ |
| 第二轮 | 子查询拆解精细化: _search_comparison 接受 extracted_years 参数 | src/retrieval.py |
| 第二轮 | 修复 ISSUE-006: app_streamlit.py 从 retrieval 导入 COMPANY_ABBREV_MAP | app_streamlit.py |
| 第二轮 | 修复 ISSUE-001/002: api_service.py 集成 QueryProcessor + 传递 intent/mentioned_companies/extracted_years | src/api_service.py |
| 第二轮 | 修复 ISSUE-005: BM25 扩展词典从硬编码改为外部 JSON 文件 | src/retrieval.py, config/ |
| 第二轮 | 新增 financial_data/trend/business_analysis 专用 Prompt | src/retrieval.py |
| 第二轮 | RAGGenerator.query 接受 extracted_years 参数 | src/retrieval.py |
