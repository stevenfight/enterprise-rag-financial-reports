# -*- coding: utf-8 -*-
# 多知识库对比查询 —— 三层公司覆盖保底逻辑（可复用代码片段）
# 编码: UTF-8
# 说明: 可直接复制到你的多知识库 RAG 项目中使用

"""
三层公司覆盖保底逻辑

适用场景:
  - 多知识库/多数据源的 RAG 系统
  - 用户查询涉及多家公司的对比分析
  - 需要在最终结果中确保每家公司都有数据代表

三层防线:
  第一层: 公平分配 —— 每家至少 N 个名额进入重排候选
  第二层: 替换策略 —— 缺失的公司替换过度代表公司的最低分结果
  第三层: 保底重新检索 —— 前两层失效时用聚焦查询重新检索
"""

from typing import List, Dict, Optional, Set


# ============================================================
# 常量配置
# ============================================================

HYBRID_TOP_K = 20          # 混合检索后进入重排的候选数
RERANK_TOP_N = 5           # 重排后最终返回的结果数
PER_COMPANY_MIN_QUOTA = 5  # 每家公司最少名额
RERANK_FALLBACK_THRESHOLD = 5.0  # 重排分数保底阈值


# ============================================================
# 第一层: 公平分配
# ============================================================

def fair_allocation(
    all_merged: List[Dict],
    company_set: Set[str],
    top_k: int = HYBRID_TOP_K,
    min_quota: int = PER_COMPANY_MIN_QUOTA,
) -> List[Dict]:
    """
    第一层防线: 多公司公平分配名额

    确保每家公司至少有 min_quota 个结果进入重排候选列表，
    防止某家公司因 hybrid 分数普遍较高而霸占所有名额。

    参数:
        all_merged: 所有公司混合融合后的结果列表(含 hybrid 分数)
        company_set: 需要覆盖的公司名称集合
        top_k: 最终候选数上限
        min_quota: 每家公司最少名额

    返回:
        公平分配后的候选列表
    """
    per_company = max(min_quota, top_k // len(company_set))

    # 按公司分桶
    company_buckets = {}
    for r in all_merged:
        cn = r.get("company_name", "")
        if cn not in company_buckets:
            company_buckets[cn] = []
        company_buckets[cn].append(r)

    # 每家取 per_company 条
    candidates = []
    for cn in company_buckets:
        # 桶内按 hybrid 分数排序
        company_buckets[cn].sort(
            key=lambda x: x.get("scores", {}).get("hybrid", 0.0),
            reverse=True,
        )
        candidates.extend(company_buckets[cn][:per_company])

    # 全局按 hybrid 分数排序
    candidates.sort(
        key=lambda x: x.get("scores", {}).get("hybrid", 0.0),
        reverse=True,
    )

    print(f"[FairAlloc] 公平分配: {', '.join(f'{cn}={len(company_buckets[cn])}' for cn in company_buckets)}, "
          f"每家至少 {per_company} 条")

    return candidates[:top_k]


# ============================================================
# 第二层: 替换策略
# ============================================================

def ensure_coverage_by_replace(
    reranked: List[Dict],
    all_scored: List[Dict],
    company_set: Set[str],
    top_n: int = RERANK_TOP_N,
    fallback_threshold: float = RERANK_FALLBACK_THRESHOLD,
) -> List[Dict]:
    """
    第二层防线: 公司覆盖替换策略

    重排后检查是否所有公司都有代表。
    缺失的公司从 all_scored 中找到最佳候选，
    替换掉过度代表公司中 rerank 最低分的结果。

    参数:
        reranked: 重排后的 top-N 结果列表
        all_scored: 所有经过重排评分的候选结果
        company_set: 需要覆盖的公司名称集合
        top_n: 最终返回的结果数
        fallback_threshold: 补入候选的最低 rerank 分数阈值

    返回:
        覆盖检查并替换后的结果列表
    """
    covered = set(r.get("company_name", "") for r in reranked)
    missing = company_set - covered

    if not missing:
        print(f"[Coverage] 公司覆盖检查通过: {', '.join(covered)} 已全部覆盖")
        return reranked

    print(f"[Coverage] 公司覆盖不足! 已覆盖: {', '.join(covered)}, 缺失: {', '.join(missing)}")

    reranked_keys = set(r.get("parent_key", "") for r in reranked)
    result = list(reranked)

    for cn in missing:
        # 从全部评分候选中找该公司的最佳补位
        best = None
        for cand in all_scored:
            if (
                cand.get("company_name", "") == cn
                and cand.get("parent_key", "") not in reranked_keys
            ):
                if best is None:
                    best = cand
                elif cand.get("scores", {}).get("rerank", 0.0) > best.get("scores", {}).get("rerank", 0.0):
                    best = cand

        if not best or best.get("scores", {}).get("rerank", 0.0) < fallback_threshold:
            print(f"[Coverage] 缺失公司 '{cn}' 无合适候选(最高 rerank="
                  f"{best.get('scores', {}).get('rerank', 'N/A') if best else 'N/A'}), "
                  f"将触发第三层保底重新检索")
            continue

        # 统计当前结果中各公司的出现次数
        company_counts = {}
        for r in result:
            rc = r.get("company_name", "")
            company_counts[rc] = company_counts.get(rc, 0) + 1

        # 找到过度代表的公司(出现 > 1 次)
        over_represented = [c for c, cnt in company_counts.items() if cnt > 1]

        if over_represented:
            # 替换过度代表公司中 rerank 最低分的结果
            lowest_idx = None
            lowest_score = float("inf")
            for i, r in enumerate(result):
                if (
                    r.get("company_name", "") in over_represented
                    and r.get("scores", {}).get("rerank", 0.0) < lowest_score
                ):
                    lowest_score = r.get("scores", {}).get("rerank", 0.0)
                    lowest_idx = i

            if lowest_idx is not None:
                removed_cn = result[lowest_idx].get("company_name", "?")
                removed_score = result[lowest_idx].get("scores", {}).get("rerank", 0.0)
                result.pop(lowest_idx)
                print(f"[Coverage] 替换: 移除 {removed_cn}(rerank={removed_score:.1f}), "
                      f"补入 {cn}(rerank={best.get('scores', {}).get('rerank', 0.0):.1f})")
        else:
            # 没有过度代表的公司，替换全局最低分
            min_idx = min(
                range(len(result)),
                key=lambda i: result[i].get("scores", {}).get("rerank", 0.0),
            )
            removed_cn = result[min_idx].get("company_name", "?")
            removed_score = result[min_idx].get("scores", {}).get("rerank", 0.0)
            result.pop(min_idx)
            print(f"[Coverage] 替换最低分: 移除 {removed_cn}(rerank={removed_score:.1f}), "
                  f"补入 {cn}(rerank={best.get('scores', {}).get('rerank', 0.0):.1f})")

        result.append(best)
        reranked_keys.add(best.get("parent_key", ""))

    # 重新按 rerank 排序
    result.sort(
        key=lambda x: x.get("scores", {}).get("rerank", 0.0),
        reverse=True,
    )

    final_covered = set(r.get("company_name", "") for r in result)
    print(f"[Coverage] 替换后最终覆盖: {', '.join(final_covered)}")

    return result[:top_n]


# ============================================================
# 第三层: 保底重新检索
# ============================================================

def fallback_retrieve_and_replace(
    result: List[Dict],
    missing_companies: Set[str],
    company_set: Set[str],
    query: str,
    key_terms: str,
    search_func,       # Callable[[query, company_name], List[Dict]]
    rerank_func,       # Callable[[query, candidates, top_n], List[Dict]]
    top_n: int = RERANK_TOP_N,
) -> List[Dict]:
    """
    第三层防线: 保底重新检索

    当前两层都失效时(某家公司在 all_scored 中也没有合适候选)，
    用聚焦查询重新检索该公司。

    参数:
        result: 当前的结果列表
        missing_companies: 仍然缺失的公司集合
        company_set: 全部需要覆盖的公司集合
        query: 原始用户查询
        key_terms: 提取的关键词(不含公司名)
        search_func: 检索函数, 签名 func(query, company_name) -> List[Dict]
        rerank_func: 重排函数, 签名 func(query, candidates, top_n) -> List[Dict]
        top_n: 最终返回的结果数

    返回:
        保底重新检索并替换后的结果列表
    """
    reranked_keys = set(r.get("parent_key", "") for r in result)

    for cn in missing_companies:
        # 构造聚焦查询
        re_query = f"{cn} {key_terms}" if key_terms else f"{cn} {query}"
        print(f"[Fallback] 保底重新检索: '{re_query}'")

        # 只检索该公司的数据
        try:
            re_merged = search_func(re_query, cn)
        except Exception as e:
            print(f"[Fallback] 重新检索失败: {e}")
            continue

        if not re_merged:
            print(f"[Fallback] 公司 '{cn}' 重新检索无结果，无法覆盖")
            continue

        # 对重新检索的结果进行重排，取 top 1
        re_reranked = rerank_func(re_query, re_merged[:3], top_n=1)

        if not re_reranked:
            print(f"[Fallback] 公司 '{cn}' 重排无结果，无法覆盖")
            continue

        best = re_reranked[0]
        best_score = best.get("scores", {}).get("rerank", 0.0)

        # 替换逻辑: 优先替换过度代表公司的最低分
        company_counts = {}
        for r in result:
            rc = r.get("company_name", "")
            company_counts[rc] = company_counts.get(rc, 0) + 1

        over_represented = [c for c, cnt in company_counts.items() if cnt > 1]

        if over_represented:
            lowest_idx = None
            lowest_score = float("inf")
            for i, r in enumerate(result):
                if (
                    r.get("company_name", "") in over_represented
                    and r.get("scores", {}).get("rerank", 0.0) < lowest_score
                ):
                    lowest_score = r.get("scores", {}).get("rerank", 0.0)
                    lowest_idx = i

            if lowest_idx is not None:
                removed_cn = result[lowest_idx].get("company_name", "?")
                removed_score = result[lowest_idx].get("scores", {}).get("rerank", 0.0)
                result.pop(lowest_idx)
                print(f"[Fallback] 重新检索替换: 移除 {removed_cn}(rerank={removed_score:.1f}), "
                      f"补入 {cn}(rerank={best_score:.1f})")
        else:
            # 替换全局最低分
            min_idx = min(
                range(len(result)),
                key=lambda i: result[i].get("scores", {}).get("rerank", 0.0),
            )
            removed_cn = result[min_idx].get("company_name", "?")
            removed_score = result[min_idx].get("scores", {}).get("rerank", 0.0)
            result.pop(min_idx)
            print(f"[Fallback] 重新检索替换最低分: 移除 {removed_cn}(rerank={removed_score:.1f}), "
                  f"补入 {cn}(rerank={best_score:.1f})")

        result.append(best)
        reranked_keys.add(best.get("parent_key", ""))

    # 重新排序并截断
    result.sort(
        key=lambda x: x.get("scores", {}).get("rerank", 0.0),
        reverse=True,
    )

    final_covered = set(r.get("company_name", "") for r in result)
    print(f"[Fallback] 保底后最终覆盖: {', '.join(final_covered)}")

    return result[:top_n]


# ============================================================
# 对比查询统一入口: 三层覆盖保底
# ============================================================

def search_with_coverage_guarantee(
    query: str,
    mentioned_companies: List[str],
    search_func,       # Callable[[query, company_name], List[Dict]]
    rerank_func,       # Callable[[query, candidates, top_n], List[Dict]]
    extract_key_terms_func,  # Callable[[query, companies], str]
    top_n: int = RERANK_TOP_N,
    top_k: int = HYBRID_TOP_K,
    min_quota: int = PER_COMPANY_MIN_QUOTA,
) -> List[Dict]:
    """
    对比查询统一入口: 拆分子查询 + 三层覆盖保底

    参数:
        query: 用户原始查询
        mentioned_companies: 查询中涉及的公司列表
        search_func: 单公司检索函数
        rerank_func: 重排函数
        extract_key_terms_func: 提取关键词函数
        top_n: 最终返回的结果数
        top_k: 混合检索后进入重排的候选数
        min_quota: 每家公司最少名额

    返回:
        确保公司覆盖的最终结果列表
    """
    print(f"\n{'='*50}")
    print(f"[CoverageSearch] 对比查询: '{query}'")
    print(f"[CoverageSearch] 涉及公司: {mentioned_companies}")
    print(f"{'='*50}")

    # Step 1: 提取关键词(去除公司名)
    key_terms = extract_key_terms_func(query, mentioned_companies)
    print(f"[CoverageSearch] 提取关键词: '{key_terms}'")

    # Step 2: 拆分子查询，每家分别检索
    per_company_quota = max(min_quota, top_k // len(mentioned_companies))
    all_merged = []

    for cn in mentioned_companies:
        sub_query = f"{cn} {key_terms}"
        print(f"[CoverageSearch] 子查询: '{sub_query}'")

        try:
            merged = search_func(sub_query, cn)
            if merged:
                all_merged.extend(merged[:per_company_quota])
                print(f"[CoverageSearch]   {cn}: 返回 {len(merged[:per_company_quota])} 条")
            else:
                print(f"[CoverageSearch]   {cn}: 无结果")
        except Exception as e:
            print(f"[CoverageSearch]   {cn}: 检索异常 - {e}")

    if not all_merged:
        print("[CoverageSearch] 所有公司检索均无结果")
        return []

    # Step 3: 第一层——公平分配
    company_set = set(mentioned_companies)
    candidates = fair_allocation(all_merged, company_set, top_k, min_quota)

    # Step 4: LLM 重排
    reranked, all_scored = rerank_func(query, candidates, top_n=top_n)

    # Step 5: 第二层——替换策略
    result = ensure_coverage_by_replace(
        reranked, all_scored, company_set, top_n
    )

    # Step 6: 第三层——保底重新检索
    covered = set(r.get("company_name", "") for r in result)
    still_missing = company_set - covered

    if still_missing:
        print(f"[CoverageSearch] 仍有缺失公司: {still_missing}，触发第三层保底")
        result = fallback_retrieve_and_replace(
            result,
            still_missing,
            company_set,
            query,
            key_terms,
            search_func,
            rerank_func,
            top_n,
        )

    # 最终覆盖检查
    final_covered = set(r.get("company_name", "") for r in result)
    all_covered = company_set.issubset(final_covered)

    print(f"[CoverageSearch] 最终结果 {len(result)} 条, "
          f"覆盖 {final_covered}, "
          f"{'全部覆盖' if all_covered else '部分覆盖(仍有缺失)'}")

    return result


# ============================================================
# 辅助函数: 提取关键词
# ============================================================

COMPANY_ABBREV_MAP = {
    "中芯国际": ["中芯"],
    "中国电信": ["电信"],
    "中国移动": ["移动"],
    "中国联通": ["联通"],
}

def extract_key_terms(query: str, company_names: List[str]) -> str:
    """
    从查询中移除公司名和连接词，提取纯关键词

    示例:
        "中国移动和中国联通和中国电信2024年的营收对比"
        → "2024年的 营收 对比"
    """
    import re

    key_terms = query
    # 移除公司全称
    for cn in company_names:
        key_terms = key_terms.replace(cn, "")
    # 移除公司简称
    for cn in company_names:
        for abbr in COMPANY_ABBREV_MAP.get(cn, []):
            key_terms = key_terms.replace(abbr, "")
    # 移除连接词
    key_terms = re.sub(r'[、，,和与及的]', ' ', key_terms)
    # 清理多余空格
    key_terms = re.sub(r'\s+', ' ', key_terms).strip()

    return key_terms


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    """
    使用示例:

    from coverage_guarantee import search_with_coverage_guarantee, extract_key_terms

    # 假设你已经实现了 search_single_company 和 llm_rerank
    def my_search(query, company_name):
        # 你的混合检索实现
        return [{"company_name": company_name, "parent_key": "...", ...}]

    def my_rerank(query, candidates, top_n):
        # 你的 LLM 重排实现
        return candidates[:top_n], candidates

    result = search_with_coverage_guarantee(
        query="中国移动和中国联通和中国电信2024年的营收对比",
        mentioned_companies=["中国移动", "中国联通", "中国电信"],
        search_func=my_search,
        rerank_func=my_rerank,
        extract_key_terms_func=extract_key_terms,
    )

    for i, r in enumerate(result):
        print(f"#{i+1}: {r['company_name']} | rerank={r['scores']['rerank']}")
    """

    print("三层公司覆盖保底逻辑代码片段已就绪，可直接 import 使用。")
    print(f"默认配置: top_k={HYBRID_TOP_K}, top_n={RERANK_TOP_N}, min_quota={PER_COMPANY_MIN_QUOTA}")