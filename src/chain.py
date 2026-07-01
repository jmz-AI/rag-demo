"""
RAG 问答链模块。

将检索到的上下文 + 用户问题组合成 Prompt，调用 LLM 生成回答。
支持：
- 带来源引用的结构化输出
- 自定义 System Prompt 模板
- 多轮对话（Memory）
"""

import logging
from typing import List, Optional, Generator

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document

from .vectorstore import VectorStore

logger = logging.getLogger(__name__)


# ── Prompt 模板 ────────────────────────────────────────────

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。你的回答基于提供的文档内容。

## 规则
1. **基于文档回答**：只使用下面「参考文档」中的信息回答问题
2. **诚实**：如果文档中没有相关信息，直接说"根据已有资料，我无法回答这个问题"
3. **引用来源**：回答后列出信息来源（文件名 + 页码）
4. **简洁清晰**：用中文回答，分点列出，避免冗长

## 参考文档
{context}"""


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])


# ── RAG Chain ──────────────────────────────────────────────

class RAGChain:
    """RAG 问答链：检索 + 生成。

    简化设计，不依赖外部 LLM API：
    - 检索模式：直接返回相关文档片段（不需要 LLM）
    - 生成模式：需要配置 LLM（支持 OpenAI / 本地模型）
    """

    def __init__(
        self,
        vector_store: VectorStore,
        llm=None,  # 可选：如果为 None，使用纯检索模式
        k: int = 4,
        score_threshold: float = 0.3,
    ):
        """
        Args:
            vector_store: 向量存储实例
            llm: LangChain ChatModel（可选），如 ChatOpenAI、ChatOllama
            k: 检索文档数量
            score_threshold: 相似度阈值
        """
        self.vector_store = vector_store
        self.llm = llm
        self.k = k
        self.score_threshold = score_threshold
        self.chat_history: List = []

    def retrieve(self, query: str) -> List[Document]:
        """检索相关文档（不生成回答）。"""
        results = self.vector_store.search(
            query=query,
            k=self.k,
            score_threshold=self.score_threshold,
        )
        return [doc for doc, _ in results]

    def retrieve_with_scores(self, query: str) -> List[tuple]:
        """检索并返回相似度分数。"""
        return self.vector_store.search(
            query=query,
            k=self.k,
            score_threshold=self.score_threshold,
        )

    def format_context(self, documents: List[Document]) -> str:
        """将检索到的文档格式化为 Prompt 上下文。"""
        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("file_name", "未知文件")
            page = doc.metadata.get("page", "未知页")
            parts.append(
                f"[文档{i}] 来源: {source} (第{page}页)\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    def format_answer_sources(self, documents: List[Document]) -> str:
        """格式化来源引用。"""
        lines = ["\n---\n📚 **参考来源**："]
        seen = set()
        for doc in documents:
            source = doc.metadata.get("file_name", "未知文件")
            page = doc.metadata.get("page", "未知")
            key = f"{source}-{page}"
            if key not in seen:
                lines.append(f"- {source}（第{page}页）")
                seen.add(key)
        return "\n".join(lines)

    def answer(self, query: str) -> str:
        """完整 RAG 问答流程：检索 + 生成。

        如果没有配置 LLM，返回纯检索结果。
        """
        if not query.strip():
            return "请提供一个问题。"

        # 1. 检索
        results = self.vector_store.search(
            query=query,
            k=self.k,
            score_threshold=self.score_threshold,
        )

        if not results:
            return "未在知识库中找到相关信息。\n\n建议：\n- 尝试更换关键词\n- 确认知识库中是否包含相关内容"

        documents = [doc for doc, _ in results]

        # 2. 如果没有 LLM，返回纯检索结果
        if self.llm is None:
            context = self.format_context(documents)
            return f"[检索到 {len(documents)} 个相关文档片段]\n\n{context}"

        # 3. 有 LLM：构建 Prompt 并生成
        context = self.format_context(documents)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(context=context)),
            *self.chat_history[-6:],  # 保留最近 3 轮对话
            HumanMessage(content=query),
        ]

        try:
            response = self.llm.invoke(messages)
            answer = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return f"LLM 调用出错: {e}\n\n回退到检索结果：\n\n{self.format_context(documents)}"

        # 4. 更新对话历史
        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(AIMessage(content=answer))

        # 5. 附上来源引用
        return answer + self.format_answer_sources(documents)

    def reset_chat(self):
        """清空对话历史（开始新话题）。"""
        self.chat_history = []
        logger.info("对话历史已清空")
