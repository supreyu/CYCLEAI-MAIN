"""
基于 LangChain + Ollama + Llama3 + FAISS 的 RAG Web 服务
启动命令: uvicorn main:app --reload
访问地址: http://127.0.0.1:8000
"""
import os
os.environ['no_proxy'] = 'localhost,127.0.0.1'
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import os
import shutil
import re
import numpy as np
import hashlib
from fastapi.staticfiles import StaticFiles
# LangChain 相关导入
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import faiss
from fastapi.middleware.cors import CORSMiddleware
import time
# ==================== 配置 ====================
MODEL_NAME = "llama3:8b"
EMBEDDING_MODEL = "nomic-embed-text"
DOCS_DIR = "./docs"

# 确保目录存在
os.makedirs(DOCS_DIR, exist_ok=True)

# 创建 FastAPI 应用
app = FastAPI(
    title="智能单车治理 RAG 系统",
    description="基于 LangChain + Ollama 的文档问答系统",
    version="1.0.0"
)

# ==================== CORS 配置（必须在路由之前）====================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源（开发环境）
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 静态文件挂载 ====================
# 挂载 template 目录
if os.path.exists("template"):
    app.mount("/static", StaticFiles(directory="template"), name="static")

# 全局变量：RAG 系统状态
rag_initialized = False
rag_chain = None
vector_store = None


# ==================== RAG 核心函数 ====================

def load_documents(data_dir=DOCS_DIR):
    """加载文档"""
    documents = []
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"文档目录不存在: {data_dir}")
    
    txt_files = [f for f in os.listdir(data_dir) if f.endswith(".txt")]
    
    if not txt_files:
        raise ValueError(f"在 {data_dir} 中没有找到 .txt 文件")
    
    for file_name in txt_files:
        file_path = os.path.join(data_dir, file_name)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append(
            Document(
                page_content=content,
                metadata={"source": file_name.replace(".txt", "")}
            )
        )
    return documents


def chinese_paragraph_chunker(text, chunk_size=250, chunk_overlap=100):
    """中文段落切分"""
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    chunks = []
    buffer = ""

    for para in paragraphs:
        sentences = re.split(r'(。|！|？|\n)', para)
        sentences = [s for s in sentences if s.strip()]
        for s in sentences:
            if len(buffer) + len(s) <= chunk_size:
                buffer += s
            else:
                if buffer:
                    chunks.append(buffer)
                buffer = buffer[-chunk_overlap:] + s if chunk_overlap < len(buffer) else buffer + s

    if buffer:
        chunks.append(buffer)

    return chunks


def init_rag_system(docs_dir=DOCS_DIR):
    """初始化 RAG 系统"""
    print("\n" + "=" * 60)
    print("🔄 开始初始化 RAG 系统...")
    print("=" * 60)
    
    # 1. 加载文档
    documents = load_documents(docs_dir)
    print(f"✅ 加载文档数量：{len(documents)}")

    # 2. 切分 chunk 并去重
    chunked_documents = []
    seen_hashes = set()
    for doc in documents:
        chunks = chinese_paragraph_chunker(doc.page_content, chunk_size=250, chunk_overlap=100)
        for i, chunk in enumerate(chunks):
            chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            if chunk_hash in seen_hashes:
                continue
            seen_hashes.add(chunk_hash)
            chunked_documents.append(
                Document(
                    page_content=chunk,
                    metadata={**doc.metadata, "chunk_index": i}
                )
            )
    print(f"✅ 切分后有效 chunk 数量（去重后）：{len(chunked_documents)}")

    # 3. Ollama Embeddings
    embedding_model = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url="http://localhost:11434"
    )
    
    # 测试连接
    print("🔌 测试 Ollama 连接...")
    try:
        test_vec = embedding_model.embed_query("测试")
        print(f"✅ 连接成功，向量维度: {len(test_vec)}")
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        raise Exception(f"Ollama 连接失败，请确保 Ollama 服务正在运行: {e}")
    
    # 4. 向量化
    print(f"🔄 准备将 {len(chunked_documents)} 个 chunks 转换为向量...")
    vectors = []
    
    for i, doc in enumerate(chunked_documents):
        try:
            vec = embedding_model.embed_query(doc.page_content)
            vectors.append(vec)
            if (i + 1) % 5 == 0 or i == len(chunked_documents) - 1:
                print(f"   进度: {i+1}/{len(chunked_documents)}")
        except Exception as e:
            print(f"❌ 处理第 {i+1} 个文档时出错: {e}")
            raise
    
    print("✅ 向量转换完成")
    
    # 5. 创建 FAISS 索引
    vectors_np = np.array(vectors).astype("float32")
    dim = vectors_np.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(vectors_np)

    docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(chunked_documents)})

    vector_store = FAISS(
        index=index,
        embedding_function=embedding_model,
        docstore=docstore,
        index_to_docstore_id={i: str(i) for i in range(len(chunked_documents))}
    )
    print("✅ FAISS 向量库创建完成")

    # 6. 创建 Prompt & LLM
    prompt_template = """请先根据你已有的知识理解回答用户的问题，仅在必要时参考以下检索到的文档内容。  
    回答要求：
    - 用简体中文
    - 尽量准确完整
    - 如果文档信息不足，可以用你自己的理解补充

    文档内容：
    {context}

    用户问题：{question}
    
    回答："""
    
    PROMPT = PromptTemplate(
        template=prompt_template, 
        input_variables=["context", "question"]
    )
    
    llm = ChatOllama(model=MODEL_NAME, base_url="http://localhost:11434")

    # 7. 创建 RAG 问答链
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    print("✅ RAG 系统初始化完成！")
    print("=" * 60 + "\n")
    
    return qa_chain, vector_store


def query_rag(qa_chain, question):
    """查询 RAG 系统"""
    result = qa_chain.invoke({"query": question})
    return result


# ==================== 数据模型 ====================

class QuestionRequest(BaseModel):
    """问题请求模型"""
    question: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "单车乱停乱放造成的城市交通问题有哪些？"
            }
        }


class AnswerResponse(BaseModel):
    """回答响应模型"""
    question: str
    answer: str
    sources: list = []
    processing_time: float = 0.0  # ✅ 添加响应时间字段


# ==================== API 路由 ====================

@app.get("/", response_class=HTMLResponse)
async def root():
    """首页 - 返回 template/index.html"""
    try:
        with open("template/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return HTMLResponse(
            content="""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>错误 - 文件未找到</title>
            </head>
            <body style="font-family: Arial; max-width: 600px; margin: 100px auto; text-align: center;">
                <h1>❌ 页面加载失败</h1>
                <p style="color: #d32f2f;">找不到 template/index.html 文件</p>
                <p>请确保 template 文件夹存在，并包含 index.html 文件</p>
                <a href="/docs" style="display: inline-block; padding: 10px 20px; background: #1976d2; color: white; text-decoration: none; border-radius: 5px; margin-top: 20px;">查看 API 文档</a>
            </body>
            </html>
            """,
            status_code=404
        )


@app.get("/health")
async def health_check():
    """健康检查"""
    global rag_initialized
    
    # 检查 Ollama 服务
    ollama_status = "未知"
    try:
        llm = ChatOllama(model=MODEL_NAME, base_url="http://localhost:11434")
        test_response = llm.invoke("test")
        ollama_status = "✅ 正常"
    except Exception as e:
        ollama_status = f"❌ 异常: {str(e)[:50]}"
    
    # 检查文档数量
    docs_count = 0
    if os.path.exists(DOCS_DIR):
        docs_count = len([f for f in os.listdir(DOCS_DIR) if f.endswith('.txt')])
    
    return {
        "status": "healthy",
        "rag_initialized": rag_initialized,
        "ollama_service": ollama_status,
        "model": MODEL_NAME,  # ✅ 修改字段名为 "model"
        "models": {
            "embedding": EMBEDDING_MODEL,
            "llm": MODEL_NAME
        },
        "docs_count": docs_count
    }


@app.post("/initialize", summary="初始化RAG系统", tags=["RAG管理"])
async def initialize_rag():
    """使用 docs 文件夹中的文档初始化 RAG 系统"""
    global rag_initialized, rag_chain, vector_store
    
    if rag_initialized:
        return {
            "status": "already_initialized",
            "message": "RAG 系统已经初始化"
        }
    
    try:
        rag_chain, vector_store = init_rag_system(docs_dir=DOCS_DIR)
        rag_initialized = True
        
        return {
            "status": "success",
            "message": "RAG 系统初始化成功",
            "documents_loaded": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"初始化失败: {str(e)}")


@app.post("/ask", response_model=AnswerResponse, summary="问答", tags=["RAG问答"])
async def ask_question(request: QuestionRequest):
    """向 RAG 系统提问"""
    global rag_initialized, rag_chain
    
    # ✅ 如果未初始化，自动初始化
    if not rag_initialized:
        try:
            print("⚠️  RAG 系统未初始化，正在自动初始化...")
            rag_chain, vector_store = init_rag_system(docs_dir=DOCS_DIR)
            rag_initialized = True
            print("✅ 自动初始化成功")
        except Exception as e:
            raise HTTPException(
                status_code=500, 
                detail=f"RAG 系统自动初始化失败: {str(e)}"
            )
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    
    try:
        # ✅ 记录开始时间
        start_time = time.time()
        
        result = query_rag(rag_chain, request.question)
        
        # ✅ 计算处理时间
        processing_time = round(time.time() - start_time, 2)
        
        # 提取源文档信息
        sources = []
        if 'source_documents' in result:
            for doc in result['source_documents']:
                sources.append({
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source": doc.metadata.get('source', 'unknown'),
                    "chunk_index": doc.metadata.get('chunk_index', 'N/A')
                })
        
        return AnswerResponse(
            question=request.question,
            answer=result.get('result', '未能生成回答'),
            sources=sources,
            processing_time=processing_time  # ✅ 返回处理时间
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")


@app.post("/reset", summary="重置系统", tags=["RAG管理"])
async def reset_system():
    """重置 RAG 系统"""
    global rag_initialized, rag_chain, vector_store
    
    rag_initialized = False
    rag_chain = None
    vector_store = None
    
    return {
        "status": "success",
        "message": "RAG 系统已重置"
    }


@app.get("/status", summary="系统状态", tags=["RAG管理"])
async def get_status():
    """获取系统当前状态"""
    global rag_initialized
    
    docs_count = 0
    if os.path.exists(DOCS_DIR):
        docs_count = len([f for f in os.listdir(DOCS_DIR) if f.endswith('.txt')])
    
    return {
        "rag_initialized": rag_initialized,
        "available_documents": docs_count,
        "docs_directory": DOCS_DIR
    }


@app.on_event("startup")
async def startup_event():
    """应用启动时执行"""
    print("\n" + "=" * 60)
    print("🚀 智能单车治理 RAG 系统启动中...")
    print("=" * 60)
    print("📍 访问地址:")
    print("   主页:     http://127.0.0.1:8000")
    print("   API文档:  http://127.0.0.1:8000/docs")
    print("=" * 60)
    print("💡 使用提示:")
    print("   1. 访问主页即可使用前端界面")
    print("   2. 系统会在首次提问时自动初始化")
    print("   3. 或手动访问 /docs 调用 /initialize 初始化")
    print("=" * 60 + "\n")


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭时执行"""
    print("\n👋 系统正在关闭...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)