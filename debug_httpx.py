"""
深度调试 httpx 连接问题
查看详细的请求和响应
"""

import httpx
import requests

print("\n" + "="*60)
print("🔍 httpx vs requests 对比测试")
print("="*60 + "\n")

BASE_URL = "http://localhost:11434"

# 测试 1: requests 的详细信息
print("1️⃣ requests 库详细测试...")
try:
    response = requests.get(f"{BASE_URL}/", timeout=5)
    print(f"   状态码: {response.status_code}")
    print(f"   Headers: {dict(response.headers)}")
    print(f"   内容: {response.text[:100]}")
except Exception as e:
    print(f"   ❌ 错误: {e}")

print()

# 测试 2: httpx 的详细信息（使用不同配置）
print("2️⃣ httpx 基础测试...")
try:
    client = httpx.Client(timeout=30.0)
    response = client.get(f"{BASE_URL}/")
    print(f"   状态码: {response.status_code}")
    print(f"   Headers: {dict(response.headers)}")
    print(f"   内容: {response.text[:100]}")
    client.close()
except Exception as e:
    print(f"   ❌ 错误: {type(e).__name__}: {e}")

print()

# 测试 3: httpx 禁用 HTTP/2
print("3️⃣ httpx 禁用 HTTP/2...")
try:
    client = httpx.Client(
        timeout=30.0,
        http2=False  # 禁用 HTTP/2
    )
    response = client.get(f"{BASE_URL}/")
    print(f"   状态码: {response.status_code}")
    print(f"   内容: {response.text[:50]}")
    client.close()
except Exception as e:
    print(f"   ❌ 错误: {type(e).__name__}: {e}")

print()

# 测试 4: httpx 使用 127.0.0.1 而不是 localhost
print("4️⃣ httpx 使用 127.0.0.1...")
try:
    client = httpx.Client(timeout=30.0)
    response = client.get("http://127.0.0.1:11434/")
    print(f"   状态码: {response.status_code}")
    print(f"   内容: {response.text[:50]}")
    client.close()
except Exception as e:
    print(f"   ❌ 错误: {type(e).__name__}: {e}")

print()

# 测试 5: httpx 增加详细日志
print("5️⃣ httpx 详细日志模式...")
import logging

# 启用详细日志
logging.basicConfig(level=logging.DEBUG)
httpx_logger = logging.getLogger("httpx")
httpx_logger.setLevel(logging.DEBUG)

try:
    print("   发送请求...")
    client = httpx.Client(timeout=30.0, http2=False)
    response = client.get(f"{BASE_URL}/")
    print(f"\n   状态码: {response.status_code}")
    client.close()
except Exception as e:
    print(f"\n   ❌ 错误: {type(e).__name__}: {e}")

print()

# 测试 6: 使用 httpx.AsyncClient
print("6️⃣ 测试 httpx AsyncClient...")
import asyncio

async def test_async():
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{BASE_URL}/")
            print(f"   状态码: {response.status_code}")
            return response.status_code
    except Exception as e:
        print(f"   ❌ 错误: {type(e).__name__}: {e}")
        return None

try:
    asyncio.run(test_async())
except Exception as e:
    print(f"   ❌ Async 测试失败: {e}")

print()

# 测试 7: 直接使用 httpcore（httpx 的底层）
print("7️⃣ 测试 httpcore...")
try:
    import httpcore
    
    with httpcore.ConnectionPool() as pool:
        response = pool.request(
            "GET",
            "http://localhost:11434/".encode()
        )
        print(f"   状态码: {response.status}")
except ImportError:
    print("   ⚠️  httpcore 未安装")
except Exception as e:
    print(f"   ❌ 错误: {type(e).__name__}: {e}")

print("\n" + "="*60)
print("📊 分析")
print("="*60)
print("""
如果：
- requests 成功 ✅
- httpx 所有配置都失败 ❌
→ 可能是 Ollama 服务的 HTTP 实现问题

解决方案：
1. 更新 Ollama 到最新版本
2. 或者修改 LangChain 使用 requests 而不是 httpx
3. 或者使用自定义的 HTTP 客户端
""")
print("="*60 + "\n")