"""
FAISS 向量存储模块。

FAISS 是 Meta 开源的高效向量相似度搜索库：
- 支持十亿级向量检索
- 纯 CPU 模式即可满足日常 RAG 需求
- 索引可持久化到磁盘，避免重复计算
"""

import logging
from pathlib import Path
from typing import List, Tuple, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .embedding import create_embeddings

logger = logging.getLogger(__name__)


class VectorStore:
    """向量存储管理器：创建 -> 保存 -> 加载 -> 搜索。"""

    def __init__(
        self,
        persist_dir: str = "./vectors",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_backend: str = "auto",
    ):
        """
        Args:
            persist_dir: FAISS 索引持久化目录
            embedding_model: sentence-transformers 模型名称
            embedding_backend: embedding 后端 ("auto", "sentence-transformers", "simple")
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.embedding_backend = embedding_backend
        self._embeddings = None
        self._store: Optional[FAISS] = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = create_embeddings(
                backend=self.embedding_backend,
                model_name=self.embedding_model,
            )
        return self._embeddings

    def build_index(self, documents: List[Document], index_name: str = "default") -> FAISS:
        """从文档列表构建 FAISS 索引。

        Args:
            documents: LangChain Document 列表（已清洗+切分）
            index_name: 索引名称，用于区分不同知识库

        Returns:
            构建好的 FAISS 向量存储
        """
        logger.info(f"开始构建向量索引 '{index_name}'，共 {len(documents)} 个文档块")

        self._store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )

        # 持久化保存
        save_path = self.persist_dir / index_name
        save_path.mkdir(parents=True, exist_ok=True)
        self._store.save_local(str(save_path))

        logger.info(f"索引已保存到: {save_path}")
        return self._store

    def load_index(self, index_name: str = "default") -> FAISS:
        """从磁盘加载已保存的 FAISS 索引。

        加载后可直接搜索，无需重新计算 Embedding。
        """
        load_path = self.persist_dir / index_name

        if not load_path.exists():
            raise FileNotFoundError(
                f"索引不存在: {load_path}。请先运行 'python cli.py build' 构建索引。"
            )

        logger.info(f"从 {load_path} 加载向量索引")

        self._store = FAISS.load_local(
            str(load_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,  # 信任本地文件
        )

        logger.info("索引加载完成")
        return self._store

    def search(
        self,
        query: str,
        k: int = 4,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """相似度搜索。

        Args:
            query: 用户查询
            k: 返回的最相似文档数
            score_threshold: 相似度阈值（0-1），低于此值的结果将被过滤。
                             注意：FAISS 返回的是 L2 距离，越小越相似。
                             这里已转换为余弦相似度。

        Returns:
            [(Document, similarity_score), ...] 列表，按相似度降序排列
        """
        if self._store is None:
            raise RuntimeError("未加载向量存储，请先调用 load_index() 或 build_index()")

        # FAISS 返回 (doc, distance) — L2 距离，越小越相似
        results = self._store.similarity_search_with_score(query, k=k)

        # 将 L2 距离转换为 0-1 的相似度分数
        scored_results = []
        for doc, distance in results:
            # L2 距离 -> 余弦相似度近似：1 / (1 + distance)
            similarity = 1.0 / (1.0 + distance)

            if score_threshold is None or similarity >= score_threshold:
                scored_results.append((doc, similarity))

        # 按相似度降序排列
        scored_results.sort(key=lambda x: x[1], reverse=True)

        return scored_results

    def search_with_filter(
        self,
        query: str,
        k: int = 4,
        metadata_filter: Optional[dict] = None,
    ) -> List[Tuple[Document, float]]:
        """带元数据过滤的相似度搜索。

        例如：只搜索某个 PDF 文件的内容
            metadata_filter={"file_name": "产品手册.pdf"}
        """
        if self._store is None:
            raise RuntimeError("未加载向量存储")

        filter_func = None
        if metadata_filter:

            def _filter(metadata: dict) -> bool:
                return all(
                    metadata.get(key) == value
                    for key, value in metadata_filter.items()
                )

            filter_func = _filter

        results = self._store.similarity_search_with_score(
            query, k=k, filter=filter_func
        )

        return [
            (doc, 1.0 / (1.0 + distance))
            for doc, distance in results
        ]

    @property
    def store(self) -> FAISS:
        if self._store is None:
            raise RuntimeError("未加载向量存储")
        return self._store
