#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
宫颈癌全周期健康管理 RAG 系统 - Streamlit 网页版
使用阿里云 DashScope 服务
"""

import os
import streamlit as st
from typing import List, Optional

# LangChain 导入
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatTongyi
from langchain_classic.chains import RetrievalQA

# ==================== 配置 ====================
# 请替换为你的阿里云 DashScope API Key
DASHSCOPE_API_KEY = "sk-5dd99a16eaf04f8db25b6604627cc8b8"  # 与命令行版相同
os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY

EMBEDDING_MODEL = "text-embedding-v4"
LLM_MODEL = "qwen-max"

KNOWLEDGE_DIR = "./cervical_cancer_knowledge"
VECTOR_STORE_PATH = "./faiss_index_cervical"

# ==================== 内置宫颈癌知识库 ====================
DEFAULT_KNOWLEDGE = [
    """
    # 宫颈癌化疗并发症管理
    常见并发症：骨髓抑制、恶心呕吐、口腔黏膜炎、感染、疲劳。
    处理措施：
    - 骨髓抑制：定期复查血常规，白细胞过低时使用升白针，避免去人群密集处。
    - 恶心呕吐：遵医嘱使用止吐药（如昂丹司琼），少食多餐，清淡饮食。
    - 口腔黏膜炎：软毛牙刷，生理盐水漱口，避免过热/刺激性食物。
    - 感染：监测体温，注意个人卫生，发热>38.5℃立即就医。
    - 疲劳：合理安排休息与轻度活动，保证营养。
    """,
    """
    # 宫颈癌康复期营养支持
    推荐高蛋白、高维生素、易消化饮食：
    - 蛋白质：鸡蛋、鱼肉、瘦肉、豆制品。
    - 维生素：西兰花、胡萝卜、猕猴桃、橙子。
    - 补血：红枣、黑木耳、动物肝脏（适量）。
    避免：辛辣、腌制、烟熏食品；戒烟戒酒。
    """,
    """
    # 心理调适与全周期关怀
    宫颈癌患者常见焦虑、抑郁，干预措施：
    - 定期使用 PHQ-9、GAD-7 量表评估。
    - 提供 AI 虚拟陪诊与心理咨询通道。
    - 鼓励家属参与，建立病友支持群。
    - 正念减压、呼吸放松练习。
    """,
    """
    # 动态风险分级与预警
    基于多源数据将患者分为低/中/高危：
    - 低风险：常规随访，推送健康科普。
    - 中风险：加强营养与运动指导，每周主动监测。
    - 高风险：预警医护人员，建议复诊或调整方案。
    预警阈值示例：体温>38.5℃，中性粒细胞<0.5×10^9/L，疼痛评分>7分。
    """,
    """
    # 医院-社区-家庭闭环管理
    平台实现数据互联：
    - 医院端：HIS 接入，出院自动生成康复计划。
    - 社区端：智慧健康小屋定期体检，数据同步。
    - 家庭端：可穿戴设备监测心率、睡眠、活动量，APP记录症状。
    形成“采集-评估-干预-反馈”闭环，降低再入院率。
    """,
    """
    # 宫颈癌筛查与预防
    - HPV疫苗接种是预防宫颈癌最有效的手段。
    - 建议21岁以上有性生活的女性定期进行TCT和HPV联合筛查。
    - 早期发现宫颈癌前病变，治愈率可达90%以上。
    """
]

# ==================== 知识库加载函数（与命令行版相同）====================
def load_custom_documents(directory: str) -> List[Document]:
    docs = []
    if not os.path.exists(directory):
        return docs
    try:
        loader = DirectoryLoader(
            directory,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            silent_errors=True
        )
        docs = loader.load()
        if docs:
            st.info(f"从 {directory} 加载了 {len(docs)} 个自定义文档。")
    except Exception as e:
        st.error(f"加载自定义文档出错：{e}")
    return docs

def load_default_knowledge() -> List[Document]:
    docs = []
    for idx, text in enumerate(DEFAULT_KNOWLEDGE):
        docs.append(Document(page_content=text, metadata={"source": f"default_{idx}"}))
    return docs

def build_vector_store(docs: List[Document], embeddings, persist_path: str) -> Optional[FAISS]:
    if not docs:
        return None
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    split_docs = text_splitter.split_documents(docs)
    vector_store = FAISS.from_documents(split_docs, embeddings)
    vector_store.save_local(persist_path)
    return vector_store

def load_or_build_vector_store(embeddings) -> Optional[FAISS]:
    if os.path.exists(VECTOR_STORE_PATH) and os.path.isdir(VECTOR_STORE_PATH):
        try:
            vector_store = FAISS.load_local(VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
            return vector_store
        except Exception as e:
            st.warning(f"加载已有向量库失败，将重新构建：{e}")
    docs = []
    custom_docs = load_custom_documents(KNOWLEDGE_DIR)
    if custom_docs:
        docs.extend(custom_docs)
    else:
        docs.extend(load_default_knowledge())
    return build_vector_store(docs, embeddings, VECTOR_STORE_PATH)

# ==================== 初始化 RAG 系统（带缓存）====================
@st.cache_resource
def init_rag_system() -> Optional[RetrievalQA]:
    """初始化检索问答链，Streamlit 会缓存结果避免重复初始化"""
    if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY == "sk-你的阿里云百炼DashScope_API_Key":
        st.error("请先设置有效的 DASHSCOPE_API_KEY")
        return None
    try:
        embeddings = DashScopeEmbeddings(
            model=EMBEDDING_MODEL,
            dashscope_api_key=DASHSCOPE_API_KEY
        )
        vector_store = load_or_build_vector_store(embeddings)
        if vector_store is None:
            return None
        
        llm = ChatTongyi(
            model=LLM_MODEL,
            dashscope_api_key=DASHSCOPE_API_KEY,
            temperature=0.3
        )
        
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=False,
            verbose=False
        )
        return qa_chain
    except Exception as e:
        st.error(f"初始化失败：{e}")
        return None

# ==================== 网页界面 ====================
st.set_page_config(page_title="智控防复 - 宫颈癌全周期健康管理", page_icon="💙", layout="wide")

st.title("💙 智控防复 · 宫颈癌全周期健康管理 RAG 系统")
st.markdown("基于检索增强生成（RAG）技术，为您提供宫颈癌化疗、康复、营养、心理等方面的专业建议。")

# 侧边栏信息
with st.sidebar:
    st.header("⚙️ 系统信息")
    st.write("✅ 系统状态：已连接阿里云百炼")
    st.write(f"📚 知识库：内置宫颈癌管理知识 + 自定义文档")
    st.write("💡 提示：你可以提问任何关于宫颈癌防治、康复、营养、心理等方面的问题")
    st.markdown("---")
    st.caption("智控防复项目 · 宫颈癌全周期管理平台")

# 初始化 RAG 系统
qa_chain = init_rag_system()

if qa_chain is None:
    st.stop()

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题，例如：宫颈癌化疗后白细胞低怎么办？"):
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 生成回答
    with st.chat_message("assistant"):
        with st.spinner("正在检索知识并生成回答..."):
            try:
                answer = qa_chain.run(prompt)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                error_msg = f"生成回答时出错：{e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})