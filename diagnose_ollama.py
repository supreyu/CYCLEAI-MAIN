"""
Ollama 服务深度诊断
找出为什么 LangChain 无法连接但 requests 可以
"""

import requests
import json
import time

print("\n" + "="*60)
print("🔍 Ollama 服务深度诊断")
print("="*60 + "\n")

BASE_URL = "http://localhost:11434"

# 测试 1: 基础连接
print("1️⃣ 测试基础 HTTP 连接...")
try:
    response = requests.get(f"{BASE_URL}/", timeout=5)
    print(f"   ✅ 状态码: {response.status_code}")
    print(f"   响应内容: {response.text}")
except Exception as e:
    print(f"   ❌ 失败: {e}")
    exit(1)

print()

# 测试 2: 测试 /api/tags
print("2️⃣ 测试 /api/tags 接口...")
try:
    response = requests.get(f"{BASE_URL}/api/tags", timeout=5)
    print(f"   ✅ 状态码: {response.status_code}")
    data = response.json()
    print(f"   模型列表:")
    for model in data.get('models', []):
        print(f"      - {model.get('name')}")
except Exception as e:
    print(f"   ❌ 失败: {e}")

print()

# 测试 3: 测试 Embeddings API（这是 LangChain 调用的）
print("3️⃣ 测试 /api/embeddings 接口...")
try:
    payload = {
        "model": "nomic-embed-text",
        "prompt": "test"
    }
    response = requests.post(
        f"{BASE_URL}/api/embeddings",
        json=payload,
        timeout=30
    )
    print(f"   状态码: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        embedding = data.get('embedding', [])
        print(f"   ✅ 成功！向量维度: {len(embedding)}")
    else:
        print(f"   ❌ 失败！响应: {response.text[:200]}")
        
except Exception as e:
    print(f"   ❌ 异常: {type(e).__name__}: {e}")

print()

# 测试 4: 测试 Generate API（这是 ChatOllama 调用的）
print("4️⃣ 测试 /api/generate 接口...")
try:
    payload = {
        "model": "llama3:8b",
        "prompt": "Say hello",
        "stream": False
    }
    print("   发送请求...")
    start_time = time.time()
    
    response = requests.post(
        f"{BASE_URL}/api/generate",
        json=payload,
        timeout=60
    )
    
    elapsed = time.time() - start_time
    print(f"   状态码: {response.status_code}")
    print(f"   耗时: {elapsed:.2f}秒")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ 成功！响应: {data.get('response', '')[:100]}")
    else:
        print(f"   ❌ 失败！响应: {response.text[:200]}")
        
except Exception as e:
    print(f"   ❌ 异常: {type(e).__name__}: {e}")

print()

# 测试 5: 测试流式 Generate（LangChain 可能使用）
print("5️⃣ 测试流式 /api/generate...")
try:
    payload = {
        "model": "llama3:8b",
        "prompt": "Hi",
        "stream": True
    }
    
    response = requests.post(
        f"{BASE_URL}/api/generate",
        json=payload,
        stream=True,
        timeout=60
    )
    
    print(f"   状态码: {response.status_code}")
    
    if response.status_code == 200:
        chunks = 0
        for line in response.iter_lines():
            if line:
                chunks += 1
                if chunks <= 2:  # 只显示前2个chunk
                    print(f"   chunk {chunks}: {line[:50]}...")
                if chunks >= 5:
                    break
        print(f"   ✅ 成功！收到 {chunks}+ 个数据块")
    else:
        print(f"   ❌ 失败！")
        
except Exception as e:
    print(f"   ❌ 异常: {type(e).__name__}: {e}")

print()

# 测试 6: 检查 Ollama 版本
print("6️⃣ 检查 Ollama 版本...")
try:
    response = requests.get(f"{BASE_URL}/api/version", timeout=5)
    if response.status_code == 200:
        version = response.json().get('version', 'unknown')
        print(f"   ✅ Ollama 版本: {version}")
    else:
        print(f"   ⚠️  无法获取版本")
except:
    print(f"   ⚠️  版本接口不可用")

print()

# 测试 7: 使用 httpx 测试（LangChain 使用的库）
print("7️⃣ 测试 httpx 库连接（LangChain 使用）...")
try:
    import httpx
    
    print(f"   httpx 版本: {httpx.__version__}")
    
    # 测试基础连接
    with httpx.Client(timeout=30.0) as client:
        response = client.get(f"{BASE_URL}/")
        print(f"   基础连接: {response.status_code}")
        
        # 测试 Embeddings
        response = client.post(
            f"{BASE_URL}/api/embeddings",
            json={"model": "nomic-embed-text", "prompt": "test"},
            timeout=30.0
        )
        print(f"   Embeddings: {response.status_code}")
        
        if response.status_code == 200:
            print(f"   ✅ httpx 连接正常！")
        else:
            print(f"   ❌ httpx 状态码: {response.status_code}")
            print(f"   响应: {response.text[:200]}")
            
except ImportError:
    print("   ⚠️  未安装 httpx")
except Exception as e:
    print(f"   ❌ httpx 测试失败: {type(e).__name__}: {e}")

print()

# 总结
print("="*60)
print("📊 诊断总结")
print("="*60)
print("""
如果：
- requests 测试都通过 ✅
- httpx 测试失败 ❌
→ 问题在 httpx 配置或兼容性

如果：
- /api/embeddings 或 /api/generate 返回非 200
→ Ollama 服务有问题，需要重启

如果：
- 所有 API 测试都通过 ✅
- 但 LangChain 仍然失败 ❌
→ 需要查看 LangChain 的详细错误日志
""")
print("="*60 + "\n")