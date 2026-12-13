#!/usr/bin/env python3
"""知源学术检索库：共用逻辑。

切分参数与参考文献判据沿用区域经济库已验证的版本：
- 切分：目标 700 字、硬上限 950 字、尾片下限 120 字、相邻片重叠 100 字
- 参考文献标记：片段前 80 字含「参考文献」、或年份＋期号标记 ≥3 次、
  或条目编号 ≥4 次，命中任一即标记 is_ref，检索时默认排除
检索与区域经济库 kb_server 保持一致：fastembed 向量 + numpy 精确内积 top-k。

本文件是共用模块，由 parse_docs.py、build_library.py、search_library.py、
doctor.py 导入使用，不单独运行，无独立参数与退出码。
"""
import os
import re
from pathlib import Path

# 本机代理环境变量里可能有会让 httpx 报错的条目，下载模型前先修正
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
MODEL_CACHE = Path.home() / ".cache" / "personal-kb" / "fastembed"

TARGET = 700
MAXLEN = 950
MINLEN = 120
OVERLAP = 100

PAGE_RE = re.compile(r"<<<PAGE\s+(\d+)>>>")


def norm(text: str) -> str:
    text = text.replace("　", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_paragraphs(paras, base_meta):
    """paras: [(page_or_None, paragraph_text), ...] -> [chunk dict]"""
    chunks = []
    buf = []
    buf_len = 0
    buf_page = None

    def flush():
        nonlocal buf, buf_len, buf_page
        if not buf:
            return
        text = "\n".join(buf)
        if len(text) < MINLEN and chunks:
            prev = chunks[-1]
            prev["text"] = prev["text"] + "\n" + text
        else:
            meta = dict(base_meta)
            meta["page"] = buf_page
            meta["text"] = text
            chunks.append(meta)
        buf, buf_len, buf_page = [], 0, None

    for page, para in paras:
        para = norm(para)
        if not para:
            continue
        pieces = [para] if len(para) <= MAXLEN else re.split(r"(?<=[。！？；])", para)
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if buf_len and buf_len + len(piece) > TARGET:
                flush()
                if chunks:
                    tail = chunks[-1]["text"][-OVERLAP:]
                    buf, buf_len, buf_page = [tail], len(tail), page
            if not buf:
                buf_page = page
            buf.append(piece)
            buf_len += len(piece)
    flush()
    return chunks


def split_pages(text: str):
    """按 <<<PAGE n>>> 切页；无标记则整篇一页（page=None）。"""
    parts = PAGE_RE.split(text)
    if len(parts) == 1:
        return [(None, text)]
    pages = []
    if parts[0].strip():
        pages.append((None, parts[0]))
    for i in range(1, len(parts), 2):
        pages.append((int(parts[i]), parts[i + 1]))
    return pages


def paras_of(text: str):
    out = []
    for page, ptext in split_pages(text):
        for para in re.split(r"\n\s*\n|\n", ptext):
            if para.strip():
                out.append((page, para))
    return out


YEAR_ISSUE = re.compile(r"(19|20)\d{2}\s*年\s*第?\s*\d+\s*[期卷]")
BRACKET_NO = re.compile(r"\[\d+\]")


def is_ref(text: str) -> bool:
    head = text[:80]
    if "参考文献" in head:
        return True
    if len(YEAR_ISSUE.findall(text)) >= 3:
        return True
    if text.count("〔") + len(BRACKET_NO.findall(text)) >= 4:
        return True
    return False


def make_encoder(model_name=DEFAULT_MODEL):
    """返回 encode(texts, batch) -> list[vec]（fastembed ONNX 路线）。"""
    from fastembed import TextEmbedding

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    fe = TextEmbedding(model_name=model_name, cache_dir=str(MODEL_CACHE))
    prefix = "passage: " if "e5" in model_name else ""

    def enc(texts, batch=64):
        if prefix:
            texts = [prefix + t for t in texts]
        return list(fe.embed(texts, batch_size=batch))

    return enc


def make_query_encoder(model_name):
    from fastembed import TextEmbedding

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    fe = TextEmbedding(model_name=model_name, cache_dir=str(MODEL_CACHE))
    prefix = "query: " if "e5" in model_name else ""

    def enc(q):
        return list(fe.embed([prefix + q]))[0]

    return enc


def source_of(r) -> str:
    src = f"{r['author']}《{r['title']}》" if r.get("author") else f"《{r['title']}》"
    if r.get("section"):
        src += f"，{r['section']}"
    if r.get("page"):
        src += f"，第 {r['page']} 页"
    return src
