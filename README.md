# RAG Knowledge Base Q&A System

基于 **LangChain + FAISS** 的本地 RAG（检索增强生成）知识库问答系统。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-green)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-orange)](https://faiss.ai)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## 项目简介

这是一个完整的 RAG（Retrieval-Augmented Generation）知识库问答系统，支持：

- 📄 **PDF 文档智能处理**：多格式兼容、自动清洗乱码、去除页眉页脚
- 🔍 **语义检索**：FAISS 向量存储，支持相似度过滤和元数据筛选
- 💬 **问答交互**：CLI 命令行 + Streamlit Web 双界面
- 🧹 **数据清洗管道**：从实际项目中沉淀的 8 步清洗流程
- 🖥️ **完全本地运行**：使用 sentence-transformers 本地模型，无需 API Key

## 架构设计

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  PDF 文件   │ --> │ 文档处理器    │ --> │ 向量存储     │
│  (data/)    │     │ 加载+清洗+切分 │     │ (FAISS)      │
└─────────────┘     └──────────────┘     └──────┬───────┘
                                                 │
                    ┌──────────────┐              │
    用户提问  -->   │  RAG Chain   │ <────────────┘
                    │ 检索+生成     │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │   回答输出   │
                    │ 带来源引用    │
                    └──────────────┘
```

### 核心模块

| 模块 | 职责 | 文件 |
|------|------|------|
| **文档处理** | PDF 加载、文本清洗、页眉页脚过滤、语义切分 | `src/document.py` |
| **向量化** | 本地 sentence-transformers 模型，支持中文 | `src/embedding.py` |
| **向量存储** | FAISS 索引构建、持久化、相似度搜索 | `src/vectorstore.py` |
| **RAG 链** | 检索 + Prompt 构建 + LLM 生成 + 来源引用 | `src/chain.py` |
| **CLI 入口** | build / search / chat 三个命令 | `cli.py` |
| **Web 界面** | Streamlit 交互式问答界面 | `streamlit_app.py` |

## 技术栈

| 层次 | 技术选型 | 选型理由 |
|------|---------|---------|
| **框架** | LangChain 0.3+ | 标准化的 RAG 组件接口，生态丰富 |
| **向量存储** | FAISS (CPU) | Meta 开源，十亿级向量检索，本地运行 |
| **向量模型** | sentence-transformers (all-MiniLM-L6-v2) | 免费、本地、384维、中文支持好 |
| **PDF 解析** | pdfplumber + PyPDF2 | 双重方案，pdfplumber 优先（保留结构） |
| **文本切分** | RecursiveCharacterTextSplitter | 段落 → 句子 → 字符 逐步降级 |
| **API 服务** | FastAPI | 异步高性能，类型安全 |
| **Web UI** | Streamlit | 零前端代码，快速搭建交互界面 |

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 准备数据

将 PDF 文件放入 `data/` 目录。项目自带了示例文档 `data/sample.pdf`（RAG 技术白皮书）。

### 3. 构建知识库索引

```bash
# 使用默认配置
python cli.py build --dir ./data

# 自定义参数
python cli.py build --dir ./data --name my_kb --chunk-size 800 --chunk-overlap 150
```

首次运行会自动下载 Embedding 模型（约 80MB），之后可离线使用。

### 4. 开始使用

**命令行搜索：**
```bash
python cli.py search "什么是RAG"
```

**命令行交互问答：**
```bash
python cli.py chat
```

**Web 界面：**
```bash
streamlit run streamlit_app.py
```

## 文档清洗管道

本项目实现了从实际项目中提炼的 **8 步文本清洗流程**：

```
原始PDF文本
   │
   ├── 1. 移除控制字符（\x00-\x1f 等不可见字符）
   ├── 2. 修复Unicode乱码（行分隔符、零宽空格、BOM等）
   ├── 3. 全角/半角标点规范化
   ├── 4. 合并多余空白行（保留段落结构）
   ├── 5. 去除首尾空白
   ├── 6. 过滤纯噪音行（无中英文内容的行）
   ├── 7. 合并被PDF强制断开的短行
   └── 8. 最终去重空白
   │
   ▼
清洗后的结构化文本
```

这些清洗规则源于我在 **聊天客服 RAG 系统** 项目中处理数百份 PDF 文档的真实经验。

## 项目结构

```
rag-demo/
├── README.md               # 项目文档
├── requirements.txt        # 依赖列表
├── .gitignore
├── cli.py                  # 命令行入口（build/search/chat）
├── streamlit_app.py        # Web 交互界面
├── src/
│   ├── __init__.py
│   ├── document.py         # PDF 加载 + 文本清洗 + 切分
│   ├── embedding.py        # 本地向量化模型
│   ├── vectorstore.py      # FAISS 向量存储管理
│   └── chain.py            # RAG 问答链
├── data/
│   └── sample.pdf          # 示例文档
└── vectors/                # FAISS 索引（.gitignore）
```

## 为什么做这个项目

1. **验证 RAG 全链路理解**：从文档加载到问答输出的完整流程
2. **沉淀数据清洗经验**：PDF 处理是 RAG 最常见的痛点，将踩坑经验代码化
3. **展示工程能力**：模块化设计、错误处理、日志、CLI/Web 双界面
4. **无需 API Key**：完全本地运行，面试演示零门槛

## 后续计划

- [ ] 支持更多文档格式（Word、Markdown、网页）
- [ ] 集成 RAGAS 评估框架
- [ ] 多路召回（BM25 + 向量）融合策略
- [ ] 支持更多本地 LLM（Ollama 集成）
- [ ] Docker 一键部署

## License

MIT
