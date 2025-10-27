import re
import os
import numpy as np
import hashlib
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import faiss

# 模型名称
MODEL_NAME = "llama3:8b"
EMBEDDING_MODEL = "nomic-embed-text"


# ===============================
# 1️⃣ 文档加载
# ===============================
def load_documents(data_dir="../docs"):
    """加载文档"""
    documents = []
    txt_files = [f for f in os.listdir(data_dir) if f.endswith(".txt")]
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


# ===============================
# 2️⃣ 中文自然段切割
# ===============================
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


# ===============================
# 3️⃣ 初始化 RAG 系统（供外部调用）
# ===============================
def init_rag_system(docs_dir="../docs"):
    """
    初始化 RAG 系统
    返回: (qa_chain, vector_store)
    """
    print(f"🔄 开始初始化 RAG 系统...")
    
    # 加载文档
    documents = load_documents(docs_dir)
    print(f"✅ 加载文档数量：{len(documents)}")

    # 切分 chunk 并去重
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

    # Ollama Embeddings + FAISS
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
        raise
    
    print(f"🔄 准备将 {len(chunked_documents)} 个 chunks 转换为向量...")
    vectors = []
    
    # 逐个处理，添加进度显示
    for i, doc in enumerate(chunked_documents):
        try:
            vec = embedding_model.embed_query(doc.page_content)
            vectors.append(vec)
            if (i + 1) % 5 == 0 or i == len(chunked_documents) - 1:
                print(f"   进度: {i+1}/{len(chunked_documents)}")
        except Exception as e:
            print(f"❌ 处理第 {i+1} 个文档时出错: {e}")
            raise
    
    print("✅ 向量转换完成。")
    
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
    print("✅ FAISS 向量库创建完成。")

    # Prompt & LLM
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
    
    llm = ChatOllama(model=MODEL_NAME)

    # RAG 问答链
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    print("✅ RAG 系统初始化完成！\n")
    
    return qa_chain, vector_store


# ===============================
# 4️⃣ 查询 RAG（供外部调用）
# ===============================
def query_rag(qa_chain, question):
    """
    查询 RAG 系统
    参数:
        qa_chain: 已初始化的问答链
        question: 用户问题
    返回:
        result: 包含 'result' 和 'source_documents' 的字典
    """
    result = qa_chain.invoke({"query": question})
    return result


# ===============================
# 5️⃣ 主程序（可直接运行）
# ===============================
if __name__ == "__main__":
    # 初始化系统
    qa_chain, vector_store = init_rag_system(docs_dir="../docs")
    
    # 测试问答
    question = "单车乱停乱放造成的城市交通问题有哪些？"
    print(f"❓ 问题: {question}\n")
    
    result = query_rag(qa_chain, question)

    print("=" * 60)
    print("🤖 模型回答:")
    print("=" * 60)
    print(result['result'])
    print()

    print("=" * 60)
    print("📚 检索到的源文档:")
    print("=" * 60)
    for i, doc in enumerate(result['source_documents'], 1):
        print(f"\n[文档 {i}]")
        print(f"来源: {doc.metadata.get('source', '未知')} | chunk_index: {doc.metadata.get('chunk_index', 'N/A')}")
        print(f"内容: {doc.page_content[:200]}...")
        print("-" * 60)