"""
Embedding 向量化模块。

支持两种后端：
1. sentence-transformers（优先）：本地模型，语义效果好，需首次下载 ~80MB
2. SimpleHashEmbeddings（后备）：纯 Python + NumPy，零依赖零下载，轻量级
"""

import hashlib
import logging
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# 默认向量维度（与 all-MiniLM-L6-v2 一致）
DEFAULT_DIM = 384


class LocalEmbeddings(Embeddings):
    """基于 sentence-transformers 的本地 Embedding 实现。

    封装为 LangChain Embeddings 接口，可直接用于其他 LangChain 组件。

    为什么选本地模型而非 OpenAI API：
    1. 免费，无需 API Key
    2. 数据处理不出本地（数据安全）
    3. 首次下载后即可离线使用
    4. 对于中文 RAG 场景，all-MiniLM-L6-v2 的效果足够好
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        """延迟加载模型（首次调用时才下载）。"""
        if self._model is None:
            logger.info(f"加载 Embedding 模型: {self.model_name}")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(
                f"模型加载完成，向量维度: {self._model.get_sentence_embedding_dimension()}"
            )
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量向量化文本。"""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """向量化查询文本。"""
        if not text:
            return []
        embedding = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding[0].tolist()


class SimpleHashEmbeddings(Embeddings):
    """基于字符 N-gram Hash 的轻量级 Embedding。

    零依赖、零下载、固定维度（384），适合演示和小规模文本。
    使用 MinHash + 特征哈希（Feature Hashing）原理：
    - 提取 1-3 字符级 n-gram
    - 哈希到固定 384 维向量
    - L2 归一化

    注意：这是 demo 级方案，语义理解不如 sentence-transformers。
    生产环境建议使用 LocalEmbeddings（sentence-transformers）。
    """

    def __init__(self, dim: int = DEFAULT_DIM, ngram_range: tuple = (1, 3)):
        self.dim = dim
        self.ngram_range = ngram_range
        self._rng = np.random.RandomState(42)
        # 为每个可能的 hash bucket 生成一个随机投影方向
        self._projection = self._rng.randn(self.dim, self.dim) * 0.1

    def _extract_ngrams(self, text: str) -> List[str]:
        """提取字符级 n-gram。"""
        ngrams = []
        text = text.lower().strip()
        if not text:
            return ["<empty>"]

        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(text) - n + 1):
                ngrams.append(text[i:i + n])

        return ngrams if ngrams else ["<empty>"]

    def _text_to_vector(self, text: str) -> np.ndarray:
        """将文本转换为固定维度向量。"""
        ngrams = self._extract_ngrams(text)
        vec = np.zeros(self.dim, dtype=np.float32)

        for ngram in set(ngrams):  # 去重，类似 MinHash
            hash_val = int(hashlib.md5(ngram.encode()).hexdigest(), 16)
            idx = hash_val % self.dim
            # 二值化：该维度是否存在此 n-gram
            vec[idx] = 1.0

        # 应用随机投影增加区分度（避免大量维度同时为 1）
        vec = vec @ self._projection

        # L2 归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量向量化文本。"""
        return [self._text_to_vector(t).tolist() for t in texts]

    def embed_query(self, text: str) -> List[float]:
        """向量化查询文本。"""
        return self._text_to_vector(text).tolist()


def create_embeddings(
    backend: str = "auto",
    model_name: str = "all-MiniLM-L6-v2",
    dim: int = DEFAULT_DIM,
) -> Embeddings:
    """智能创建 Embeddings 实例。

    Args:
        backend: "auto" 自动选择, "sentence-transformers" 强制使用 ST,
                 "simple" 强制使用纯 Python 方案
        model_name: sentence-transformers 模型名称（仅 ST 后端使用）
        dim: 向量维度（仅 simple 后端使用）

    Returns:
        LangChain Embeddings 实例
    """
    if backend == "simple":
        logger.info("使用 SimpleHashEmbeddings（纯 Python，零下载）")
        return SimpleHashEmbeddings(dim=dim)

    if backend == "sentence-transformers":
        logger.info(f"使用 sentence-transformers: {model_name}")
        return LocalEmbeddings(model_name=model_name)

    # auto: 优先尝试 sentence-transformers，失败则回退
    try:
        from sentence_transformers import SentenceTransformer

        logger.info(f"auto 模式：使用 sentence-transformers ({model_name})")
        return LocalEmbeddings(model_name=model_name)
    except (ImportError, OSError, RuntimeError) as e:
        logger.warning(f"sentence-transformers 不可用 ({e})，回退到 SimpleHashEmbeddings")
        return SimpleHashEmbeddings(dim=dim)


# 常用别名，不同场景用的模型
EMBEDDING_MODELS = {
    "default": "all-MiniLM-L6-v2",                    # 384维，轻量快速
    "multilingual": "paraphrase-multilingual-MiniLM-L12-v2",  # 384维，多语言优化
    "chinese": "shibing624/text2vec-base-chinese",    # 768维，中文专用
}
