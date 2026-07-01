"""
PDF 文档加载与数据清洗模块。

这个模块是我在实际项目中积累的 PDF 处理经验沉淀：
- 处理多格式 PDF（扫描件、文字型、混合型）
- 清洗编码异常、乱码字符、多余空白
- 去除页眉页脚等噪音文本
- 智能切分保持语义完整
"""

import re
import logging
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class PDFDocumentProcessor:
    """PDF 文档处理器：加载 -> 清洗 -> 切分 -> 输出结构化文档。"""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Optional[List[str]] = None,
    ):
        """
        Args:
            chunk_size: 每个文本块的最大字符数
            chunk_overlap: 相邻块之间的重叠字符数（保持上下文连贯）
            separators: 切分优先级，默认按段落 -> 句子 -> 空格 -> 字符
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", " ", ""]

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )

    # ── 文本清洗 ────────────────────────────────────────────

    @staticmethod
    def clean_text(text: str) -> str:
        """清洗从 PDF 提取的原始文本。

        这是我在聊天客服 RAG 项目中实际踩过的坑：
        - PDF 提取时常出现乱码、控制字符、异常换行
        - 扫描件 OCR 结果有识别错误
        - 中文标点可能被错误编码
        """
        if not text or not text.strip():
            return ""

        cleaned = text

        # 1. 移除不可见控制字符（保留换行和制表符用于后续结构判断）
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", cleaned)

        # 2. 修复常见 PDF 提取乱码
        replacements = {
            "\u2028": "\n",  # Unicode 行分隔符 -> 换行
            "\u2029": "\n\n",  # Unicode 段分隔符 -> 段落
            "\xa0": " ",  # 不换行空格 -> 普通空格
            "\u200b": "",  # 零宽空格 -> 删除
            "\u200e": "",  # 左至右标记 -> 删除
            "\ufeff": "",  # BOM -> 删除
            "�": "",  # 替换字符 -> 删除
        }
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)

        # 3. 修复中文编码异常（全角半角标点混用）
        cleaned = re.sub(r"[\uff01-\uff5e]", lambda m: _normalize_fullwidth(m.group()), cleaned)

        # 4. 合并多余空白行（保留段落结构）
        cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)
        cleaned = re.sub(r"\n{3}", "\n\n", cleaned)

        # 5. 去除行首行尾空白
        lines = [line.strip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)

        # 6. 删除完全由非中英文组成的行（噪音行）
        cleaned = "\n".join(
            line for line in cleaned.split("\n")
            if re.search(r"[\u4e00-\u9fff\w]", line)
        )

        # 7. 合并被 PDF 强制断开的短行（长度 < 20 且以非标点结尾的可能是断行）
        lines = cleaned.split("\n")
        merged = []
        buffer = ""
        for line in lines:
            if len(line) < 20 and not re.search(r"[。！？.!?;；]$", line):
                buffer += line
            else:
                if buffer:
                    merged.append(buffer + line)
                    buffer = ""
                else:
                    merged.append(line)
        if buffer:
            merged.append(buffer)

        cleaned = "\n".join(merged)

        # 8. 最终去重空白
        cleaned = re.sub(r" {2,}", " ", cleaned)
        cleaned = cleaned.strip()

        return cleaned

    @staticmethod
    def remove_headers_footers(
        text: str,
        header_pattern: Optional[str] = None,
        footer_pattern: Optional[str] = None,
    ) -> str:
        """移除页眉页脚等重复噪音。

        Args:
            header_pattern: 自定义页眉匹配正则
            footer_pattern: 自定义页脚匹配正则（如 "第X页"）

        常见页眉页脚模式：
        - "第X页 / 共Y页"
        - 页码数字单独一行
        - 重复出现的文档标题
        """
        lines = text.split("\n")
        result = []

        # 默认页脚模式：页码相关
        default_footer = re.compile(
            r"^\s*(第\s*\d+\s*页|Page\s*\d+|\d+\s*/\s*\d+|\-\s*\d+\s*\-)\s*$",
            re.IGNORECASE,
        )

        for line in lines:
            stripped = line.strip()

            # 跳过纯页码行
            if default_footer.match(stripped):
                continue

            # 跳过自定义模式
            if footer_pattern and re.search(footer_pattern, stripped):
                continue
            if header_pattern and re.search(header_pattern, stripped):
                continue

            result.append(line)

        return "\n".join(result)

    # ── PDF 加载 ────────────────────────────────────────────

    def load_pdf(self, pdf_path: Path) -> List[Document]:
        """加载单个 PDF 文件，返回 LangChain Document 列表。

        先用 pdfplumber 提取（保留更多结构信息），
        失败时回退到 PyPDF2。
        """
        logger.info(f"加载 PDF: {pdf_path}")

        documents = []
        try:
            import pdfplumber

            with pdfplumber.open(str(pdf_path)) as pdf:
                for i, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text and text.strip():
                        # 清洗文本
                        cleaned = self.clean_text(text)
                        # 去除页眉页脚
                        cleaned = self.remove_headers_footers(cleaned)
                        if cleaned:
                            documents.append(
                                Document(
                                    page_content=cleaned,
                                    metadata={
                                        "source": str(pdf_path),
                                        "page": i,
                                        "file_name": pdf_path.name,
                                    },
                                )
                            )
        except Exception as e:
            logger.warning(f"pdfplumber 加载失败 ({e})，回退到 PyPDF2")
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            # 仍然执行清洗
            for doc in documents:
                doc.page_content = self.clean_text(doc.page_content)
                doc.page_content = self.remove_headers_footers(doc.page_content)

        logger.info(f"从 {pdf_path.name} 加载了 {len(documents)} 页")
        return documents

    def load_directory(self, dir_path: Path, recursive: bool = True) -> List[Document]:
        """批量加载目录下所有 PDF 文件。"""
        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = list(dir_path.glob(pattern))

        logger.info(f"发现 {len(pdf_files)} 个 PDF 文件")

        all_docs = []
        for pdf_file in pdf_files:
            try:
                docs = self.load_pdf(pdf_file)
                all_docs.extend(docs)
            except Exception as e:
                logger.error(f"加载 {pdf_file.name} 失败: {e}")
                continue

        logger.info(f"共加载 {len(all_docs)} 个文档页")
        return all_docs

    # ── 文本切分 ────────────────────────────────────────────

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """将文档切分为合适大小的文本块。

        使用 RecursiveCharacterTextSplitter：
        - 优先按段落切分（\n\n）
        - 段落太长则按句子切分（。.）
        - 最后按字符切分
        - chunk_overlap 保证上下文不丢失
        """
        logger.info(f"切分 {len(documents)} 个文档页")

        chunks = self.text_splitter.split_documents(documents)

        # 过滤掉空块和过短块
        chunks = [
            chunk for chunk in chunks
            if chunk.page_content and len(chunk.page_content.strip()) >= 20
        ]

        logger.info(f"切分后共 {len(chunks)} 个文本块")
        return chunks

    # ── 一站式处理 ──────────────────────────────────────────

    def process(self, source: Path) -> List[Document]:
        """一站式处理入口：加载 -> 清洗 -> 切分。"""
        if source.is_file():
            documents = self.load_pdf(source)
        elif source.is_dir():
            documents = self.load_directory(source)
        else:
            raise ValueError(f"无效的路径: {source}")

        if not documents:
            raise ValueError(f"未从 {source} 提取到任何文本")

        chunks = self.split_documents(documents)
        return chunks


def _normalize_fullwidth(char: str) -> str:
    """将全角标点转换为半角（英文环境下常见）。"""
    code = ord(char)
    if 0xFF01 <= code <= 0xFF5E:
        return chr(code - 0xFEE0)
    return char
