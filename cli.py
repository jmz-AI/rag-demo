#!/usr/bin/env python3
"""
RAG Knowledge Base CLI

Usage:
  python cli.py build --dir ./data          # 构建知识库索引
  python cli.py search "什么是RAG"           # 单次查询
  python cli.py chat                         # 交互式对话
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

from src.document import PDFDocumentProcessor
from src.vectorstore import VectorStore
from src.chain import RAGChain

# ── 配置 ───────────────────────────────────────────────────

# Windows 控制台可能不支持 emoji，使用文本符号
if os.name == "nt":
    ICONS = {
        "file": "[FILE]",
        "db": "[DB]",
        "search": "[>>]",
        "ok": "[OK]",
        "warn": "[!]",
        "chat": "[Q]",
    }
else:
    ICONS = {
        "file": "\U0001f4c4",
        "db": "\U0001f4be",
        "search": "\U0001f50d",
        "ok": "\u2705",
        "warn": "\u26a0",
        "chat": "\U0001f4ac",
    }

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rag-demo")
console = Console()


# ── 命令 ───────────────────────────────────────────────────

def cmd_build(args):
    """构建知识库索引。"""
    source = Path(args.dir)
    if not source.exists():
        console.print(f"[red]目录不存在: {source}[/red]")
        sys.exit(1)

    console.print(Panel.fit(
        f"数据目录: {source}\n索引名称: {args.name}\n块大小: {args.chunk_size} / 重叠: {args.chunk_overlap}",
        title="构建知识库",
    ))

    # 加载 + 清洗 + 切分
    processor = PDFDocumentProcessor(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    documents = processor.process(source)

    # 构建向量索引
    store = VectorStore(persist_dir=args.persist_dir)
    store.build_index(documents, index_name=args.name)

    console.print(f"\n[green]{ICONS['ok']} 知识库构建完成！[/green]")
    console.print(f"  - 文档块数: {len(documents)}")
    console.print(f"  - 索引位置: {args.persist_dir}/{args.name}")


def cmd_search(args):
    """搜索知识库。"""
    store = VectorStore(persist_dir=args.persist_dir)
    store.load_index(args.name)

    chain = RAGChain(store, k=args.k, score_threshold=args.threshold)
    results = chain.retrieve_with_scores(args.query)

    if not results:
        console.print("[yellow]未找到相关结果[/yellow]")
        return

    table = Table(title=f"搜索结果: {args.query}", show_lines=True)
    table.add_column("#", style="dim")
    table.add_column("相似度", justify="right")
    table.add_column("来源", style="cyan")
    table.add_column("内容片段", max_width=80)

    for i, (doc, score) in enumerate(results, 1):
        table.add_row(
            str(i),
            f"{score:.4f}",
            f"{doc.metadata.get('file_name', '?')}:{doc.metadata.get('page', '?')}",
            doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""),
        )

    console.print(table)


def cmd_chat(args):
    """交互式问答。"""
    store = VectorStore(persist_dir=args.persist_dir)
    store.load_index(args.name)

    chain = RAGChain(store, k=args.k, score_threshold=args.threshold)

    console.print(Panel.fit(
        "输入问题开始查询，输入 :clear 清空对话，输入 :quit 退出",
        title="RAG 知识库问答",
    ))

    while True:
        try:
            query = console.input("\n[bold cyan]提问[/bold cyan] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n再见！")
            break

        if not query:
            continue

        if query == ":quit":
            console.print("再见！")
            break

        if query == ":clear":
            chain.reset_chat()
            console.print("[green]对话历史已清空[/green]")
            continue

        # 回答
        with console.status("[bold green]正在检索...[/bold green]"):
            answer = chain.answer(query)

        console.print(Markdown(answer))


# ── 入口 ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RAG 知识库问答系统 - LangChain + FAISS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python cli.py build --dir ./data
  python cli.py search "什么是RAG"
  python cli.py chat
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # build 命令
    build_parser = subparsers.add_parser("build", help="构建知识库索引")
    build_parser.add_argument("--dir", default="./data", help="PDF 文件目录")
    build_parser.add_argument("--name", default="default", help="索引名称")
    build_parser.add_argument("--chunk-size", type=int, default=800, help="文本块大小")
    build_parser.add_argument("--chunk-overlap", type=int, default=150, help="块重叠大小")
    build_parser.add_argument("--persist-dir", default="./vectors", help="索引保存目录")
    build_parser.set_defaults(func=cmd_build)

    # search 命令
    search_parser = subparsers.add_parser("search", help="搜索知识库")
    search_parser.add_argument("query", help="搜索查询")
    search_parser.add_argument("--name", default="default", help="索引名称")
    search_parser.add_argument("--k", type=int, default=4, help="返回结果数")
    search_parser.add_argument("--threshold", type=float, default=0.3, help="相似度阈值")
    search_parser.add_argument("--persist-dir", default="./vectors", help="索引目录")
    search_parser.set_defaults(func=cmd_search)

    # chat 命令
    chat_parser = subparsers.add_parser("chat", help="交互式问答")
    chat_parser.add_argument("--name", default="default", help="索引名称")
    chat_parser.add_argument("--k", type=int, default=4, help="返回结果数")
    chat_parser.add_argument("--threshold", type=float, default=0.3, help="相似度阈值")
    chat_parser.add_argument("--persist-dir", default="./vectors", help="索引目录")
    chat_parser.set_defaults(func=cmd_chat)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
