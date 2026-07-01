"""
RAG 知识库问答系统 - Web 界面

启动: streamlit run streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

# 设置页面
st.set_page_config(
    page_title="RAG 知识库问答",
    page_icon="📚",
    layout="wide",
)

# 导入项目模块
sys.path.insert(0, str(Path(__file__).parent))

from src.vectorstore import VectorStore
from src.chain import RAGChain


@st.cache_resource
def load_store(persist_dir: str, index_name: str):
    """缓存加载向量存储（避免重复加载模型）。"""
    store = VectorStore(persist_dir=persist_dir)
    store.load_index(index_name)
    return store


def main():
    st.title("📚 RAG 知识库问答系统")
    st.caption("基于 LangChain + FAISS 的本地 RAG 演示")

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 配置")

        persist_dir = st.text_input("索引目录", value="./vectors")
        index_name = st.text_input("索引名称", value="default")

        k = st.slider("检索文档数", min_value=1, max_value=10, value=4)
        threshold = st.slider("相似度阈值", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

        if st.button("🔄 清空对话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chain.reset_chat()
            st.rerun()

        st.divider()

        st.markdown("""
        ### 关于本项目
        - **框架**: LangChain + FAISS
        - **Embedding**: sentence-transformers
        - **特点**: 本地运行，无需 API Key
        - **特点**: PDF 文档智能清洗
        """)

    # 初始化
    if "chain" not in st.session_state:
        try:
            store = load_store(persist_dir, index_name)
            st.session_state.store = store
            st.session_state.chain = RAGChain(store, k=k, score_threshold=threshold)
            st.session_state.messages = []
        except FileNotFoundError:
            st.error("❌ 未找到向量索引，请先运行 `python cli.py build --dir ./data`")
            st.stop()

    # 聊天界面
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("输入你的问题..."):
        # 用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # AI 回答
        with st.chat_message("assistant"):
            with st.spinner("正在检索知识库..."):
                chain = st.session_state.chain
                chain.k = k
                chain.score_threshold = threshold
                answer = chain.answer(prompt)

            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
