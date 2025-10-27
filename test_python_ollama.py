"""
测试 Python 是否能连接到 Ollama
这个脚本会帮你找出问题所在
"""

import requests
import json

print("\n" + "="*60)
print("🔍 测试 Python 连接到 Ollama")
print("="*60 + "\n")

# 测试 1: 使用 requests 库测试
print("1️⃣ 测试 requests 库连接...")
try:
    response = requests.get("http://localhost:11434/", timeout=5)
    print(f"   ✅ 成功！状态码: {response.status_code}")
    print(f"   响应内容: {response.text}")
except requests.exceptions.ConnectionError as e:
    print(f"   ❌ 连接错误: {e}")
    print("   可能原因: 代理设置、防火墙、或网络配置问题")
except requests.exceptions.Timeout:
    print(f"   ❌ 连接超时")
except Exception as e:
    print(f"   ❌ 其他错误: {type(e).__name__}: {e}")

print()

# 测试 2: 测试 API tags 接口
print("2️⃣ 测试 /api/tags 接口...")
try:
    response = requests.get("http://localhost:11434/api/tags", timeout=5)
    print(f"   ✅ 成功！状态码: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        models = data.get('models', [])
        print(f"   找到 {len(models)} 个模型:")
        for model in models:
            print(f"      - {model.get('name')}")
except Exception as e:
    print(f"   ❌ 错误: {type(e).__name__}: {e}")

print()

# 测试 3: 使用 LangChain 测试
print("3️⃣ 测试 LangChain Ollama 连接...")
try:
    from langchain_ollama import OllamaEmbeddings, ChatOllama
    
    # 测试 Embeddings
    print("   测试 OllamaEmbeddings...")
    try:
        embedding_model = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url="http://localhost:11434"
        )
        test_vec = embedding_model.embed_query("测试")
        print(f"   ✅ Embeddings 成功！向量维度: {len(test_vec)}")
    except Exception as e:
        print(f"   ❌ Embeddings 失败: {type(e).__name__}: {e}")
    
    # 测试 ChatOllama
    print("   测试 ChatOllama...")
    try:
        llm = ChatOllama(
            model="llama3:8b",
            base_url="http://localhost:11434"
        )
        response = llm.invoke("test")
        print(f"   ✅ ChatOllama 成功！")
    except Exception as e:
        print(f"   ❌ ChatOllama 失败: {type(e).__name__}: {e}")
        
except ImportError:
    print("   ❌ 未安装 langchain-ollama")
    print("   请运行: pip install langchain-ollama")

print()

# 测试 4: 检查代理设置
print("4️⃣ 检查代理设置...")
import os
http_proxy = os.environ.get('HTTP_PROXY') or os.environ.get('http_proxy')
https_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
no_proxy = os.environ.get('NO_PROXY') or os.environ.get('no_proxy')

if http_proxy or https_proxy:
    print(f"   ⚠️  检测到代理设置:")
    if http_proxy:
        print(f"      HTTP_PROXY: {http_proxy}")
    if https_proxy:
        print(f"      HTTPS_PROXY: {https_proxy}")
    if no_proxy:
        print(f"      NO_PROXY: {no_proxy}")
    
    print("\n   💡 建议: 在请求 localhost 时禁用代理")
    print("   可以在代码中添加:")
    print("   requests.get(url, proxies={'http': None, 'https': None})")
else:
    print("   ✅ 没有检测到代理设置")

print()

# 测试 5: 尝试不同的地址
print("5️⃣ 测试不同的 URL 格式...")
test_urls = [
    "http://localhost:11434",
    "http://127.0.0.1:11434",
    "http://0.0.0.0:11434",
]

for url in test_urls:
    try:
        response = requests.get(
            f"{url}/",
            timeout=2,
            proxies={'http': None, 'https': None}  # 禁用代理
        )
        if response.status_code == 200:
            print(f"   ✅ {url} - 成功")
        else:
            print(f"   ⚠️  {url} - 状态码 {response.status_code}")
    except Exception as e:
        print(f"   ❌ {url} - 失败: {type(e).__name__}")

print("\n" + "="*60)
print("✅ 测试完成")
print("="*60 + "\n")

# 提供建议
print("💡 根据测试结果:")
print("\n如果 requests 测试失败但 PowerShell curl 成功:")
print("   → 可能是 Python 的代理设置问题")
print("   → 解决方案: 在代码中禁用代理\n")

print("如果所有测试都失败:")
print("   → Ollama 可能没有监听正确的地址")
print("   → 检查 Ollama 启动日志\n")

print("如果 requests 成功但 LangChain 失败:")
print("   → 可能是 LangChain 版本问题")
print("   → 更新: pip install --upgrade langchain-ollama\n")