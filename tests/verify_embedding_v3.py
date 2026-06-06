# -*- coding: utf-8 -*-
"""API 验证脚本: 测试 text-embedding-v3 可用性"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from retrieval import get_api_key
import dashscope
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

api_key = get_api_key()
dashscope.api_key = api_key

print("--- 测试 text-embedding-v3 ---")
resp = dashscope.TextEmbedding.call(model="text-embedding-v3", input=["中芯国际2024年营业收入"])
print(f"状态码: {resp.status_code}")
if resp.status_code == 200:
    emb = resp.output["embeddings"][0]["embedding"]
    print(f"维度: {len(emb)}")
    print(f"前5个值: {emb[:5]}")
else:
    print(f"错误: {resp.message}")

print("--- 测试长文本 ---")
long_text = "测试文本" * 500
resp2 = dashscope.TextEmbedding.call(model="text-embedding-v3", input=[long_text])
print(f"长文本状态码: {resp2.status_code}")
if resp2.status_code == 200:
    print("长文本支持正常")
else:
    print(f"长文本错误: {resp2.message}")
