# -*- coding: utf-8 -*-
"""API 验证脚本: 测试 DashScope 可用的重排模型"""
import sys
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieval import get_api_key
import dashscope

api_key = get_api_key()
dashscope.api_key = api_key

rerank_models = [
    "gte-rerank",
    "gte-rerank-v2",
    "bge-rerank-v2-m3",
    "bge-rerank-base",
    "bge-rerank-large",
]

for model_name in rerank_models:
    print(f"--- 测试 {model_name} ---")
    try:
        resp = dashscope.TextReRank.call(
            model=model_name,
            query="中芯国际2024年营收",
            documents=[
                "中芯国际2024年营业收入为577.96亿元",
                "中国移动2024年营收超过1万亿元",
            ],
            top_n=2,
            return_documents=True,
        )
        print(f"  状态码: {resp.status_code}")
        if resp.status_code == 200:
            for r in resp.output["results"]:
                print(f"  index={r['index']}, score={r['relevance_score']:.4f}")
        else:
            print(f"  错误: {resp.message}")
    except Exception as e:
        print(f"  异常: {e}")
