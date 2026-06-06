# -*- coding: utf-8 -*-
"""API 验证脚本: 测试 gte-rerank 和 qwen-max 可用性"""
import sys
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieval import get_api_key
import dashscope

api_key = get_api_key()
dashscope.api_key = api_key

# 测试 gte-rerank
print("--- 测试 gte-rerank ---")
try:
    resp = dashscope.TextReRank.call(
        model="gte-rerank",
        query="中芯国际2024年营收",
        documents=[
            "中芯国际2024年营业收入为577.96亿元",
            "中国移动2024年营收超过1万亿元",
            "今天天气晴朗适合出行",
        ],
        top_n=3,
        return_documents=True,
    )
    print(f"状态码: {resp.status_code}")
    if resp.status_code == 200:
        for r in resp.output["results"]:
            print(f"  index={r['index']}, relevance_score={r['relevance_score']:.4f}, text={r['document']['text'][:50]}")
    else:
        print(f"错误: {resp.message}")
except Exception as e:
    print(f"异常: {e}")

# 测试 qwen-max
print("--- 测试 qwen-max ---")
try:
    resp = dashscope.Generation.call(
        model="qwen-max",
        prompt="请用一句话回答: 1+1等于几?",
        max_tokens=100,
        temperature=0.0,
        result_format="message",
    )
    print(f"状态码: {resp.status_code}")
    if resp.status_code == 200:
        content = resp.output["choices"][0]["message"]["content"].strip()
        print(f"回答: {content}")
    else:
        print(f"错误: {resp.message}")
except Exception as e:
    print(f"异常: {e}")
