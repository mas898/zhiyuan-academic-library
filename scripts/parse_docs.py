#!/usr/bin/env python3
"""解析一个文件夹里的 PDF / Word 文献，输出每篇的纯文本与元数据（JSONL）。

- PDF：pypdf 逐页提取，正文里插入 <<<PAGE n>>> 页码标记
- docx：python-docx 按段落提取（无页码）
- doc：旧版 Word 二进制格式，python-docx 读不了，解析失败会如实记录并跳过

篇名：优先从首页文本按启发式提取，提取不到用文件名（去扩展名与序号前缀）。
作者：优先从文件名尾段认（如「…_栾秋琳.pdf」），其次从篇名下一行认，认不出留空。

用法：
  python parse_docs.py <文献文件夹> [--out parsed.jsonl]
不带 --out 时 JSONL 打到标准输出，摘要打到标准错误。

参数：位置参数为文献文件夹路径；--out 为可选的 JSONL 输出文件路径。
退出码：0＝扫描完成（单篇解析失败只记录在该篇的 status 字段里，不影响退出码）；
  1＝输入文件夹不存在。
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".doc"}

HEADER_HINTS = ("DOI", "doi", "http", "中图分类号", "文章编号", "收稿日期",
                "文献标识码", "期刊", "学报", "第", "期", "卷")
NAME_RE = re.compile(r"^[\u4e00-\u9fa5]{2,4}$")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_files(root: Path):
    """递归找可解析文件，跳过隐藏文件与 ._* 资源叉文件。"""
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.name.startswith("._"):
            continue
        out.append(p)
    return out


def extract_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        t = page.extract_text() or ""
        pages.append(f"<<<PAGE {i}>>>\n{t}")
    return "\n".join(pages)


def extract_docx(path: Path) -> str:
    import docx

    doc = docx.Document(str(path))
    paras = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paras.append(cell.text)
    return "\n\n".join(paras)


def clean_stem(stem: str) -> str:
    stem = re.sub(r"^\d+[-_、. ]*", "", stem)
    stem = re.sub(r"\s*\(\d+\)\s*$", "", stem)
    # 从知网等渠道存盘的文件名常带字面省略号（篇名被截断），去掉以免污染出处
    stem = stem.replace("...", "").replace("…", "")
    return stem.strip(" _-")


def title_from_filename(path: Path) -> str:
    stem = clean_stem(path.stem)
    # 文件名常以「篇名_作者」组织，去掉尾段作者后剩下的更像篇名
    parts = re.split(r"[_＿]", stem)
    if len(parts) >= 2 and NAME_RE.match(parts[-1].strip()):
        stem = "_".join(parts[:-1]).strip()
    return stem


def author_from_filename(path: Path) -> str:
    parts = re.split(r"[_＿]", clean_stem(path.stem))
    if len(parts) >= 2 and NAME_RE.match(parts[-1].strip()):
        return parts[-1].strip()
    return ""


AFFIL_HINTS = ("大学", "学院", "研究院", "研究所", "研究中心", "学校", "公司", "银行", "委员会")
DATE_LINE = re.compile(r"^\d{4}\s*年\s*\d{1,2}\s*月")
VOL_LINE = re.compile(r"第\s*\d+\s*[期卷]|Vol\.|No\.")


def _is_header_line(line: str) -> bool:
    if any(h in line for h in ("DOI", "doi", "http", "中图分类号", "文章编号",
                               "收稿日期", "文献标识码", "基金项目")):
        return True
    if DATE_LINE.match(line) or VOL_LINE.search(line):
        return True
    # 以数字、标点为主的行不是篇名
    if sum(ch.isdigit() or ch in " .．·—-/年月日" for ch in line) > len(line) * 0.6:
        return True
    return False


def guess_title_author(text: str, path: Path):
    """启发式提取篇名与作者。

    篇名：以「摘要」为锚点，取其之前过滤掉期刊版头（日期、卷期、DOI 等）
    后最长的一行；找不到锚点时回退文件名。
    作者：文件名尾段优先；其次取篇名与摘要之间、且下一行是单位行的姓名行；
    没有单位行佐证的一律不认，避免把正文词句误认成作者。
    """
    # PDF 只看第一页；docx 看前 80 行
    first = text.split("<<<PAGE 2>>>")[0]
    lines = [l.strip() for l in first.splitlines() if l.strip()]
    lines = [l for l in lines if not l.startswith("<<<PAGE")][:80]

    anchor = next((i for i, l in enumerate(lines)
                   if l.replace(" ", "").replace("　", "")[:3].startswith("摘要")), None)
    region = lines[:anchor] if anchor is not None else lines[:12]

    # 文件名篇名够长时优先信文件名：学术用户多按篇名存文件，
    # 比从 PDF 文字层猜更稳（文字层顺序还可能被提取工具打乱）
    fn_title = title_from_filename(path)
    title, title_idx = "", -1
    if len(fn_title) >= 15:
        title = fn_title
    else:
        for i, line in enumerate(region):
            if _is_header_line(line) or not (10 <= len(line) <= 60):
                continue
            if "。" in line or "；" in line:  # 带句号的是正文句，不是篇名
                continue
            if re.match(r"^第[一二三四五六七八九十百\d]+[章节篇]", line):  # 目录行
                continue
            if re.match(r"^\d+(\.\d+)+\s", line):  # 编号标题行（如 1.1.1 选题的背景）
                continue
            if len(line) > len(title):
                title, title_idx = re.sub(r"[*＊#\s]+$", "", line), i
        if not title:
            title = fn_title

    author = author_from_filename(path)
    if not author and title_idx >= 0:
        end = anchor if anchor is not None else min(len(lines), title_idx + 4)
        for j in range(title_idx + 1, end):
            cleaned = re.sub(r"[\d*＊∗①②③④⑤（）()\[\]]", "", lines[j]).replace(" ", "")
            tokens = [t for t in re.split(r"[、，,·]", cleaned) if t]
            if not (1 <= len(tokens) <= 4 and all(NAME_RE.match(t) for t in tokens)):
                continue
            nxt = lines[j + 1] if j + 1 < len(lines) else ""
            if any(h in nxt for h in AFFIL_HINTS) or any(h in lines[j] for h in AFFIL_HINTS):
                author = "、".join(tokens)
                break
    return title, author


def parse_file(path: Path, root: Path) -> dict:
    rec = {
        "rel_path": str(path.relative_to(root)),
        "source_path": str(path),
        "ext": path.suffix.lower(),
        "sha256": sha256_of(path),
        "title": "",
        "author": "",
        "text": "",
        "n_chars": 0,
        "status": "ok",
        "error": "",
    }
    try:
        if rec["ext"] == ".pdf":
            text = extract_pdf(path)
        elif rec["ext"] == ".docx":
            text = extract_docx(path)
        else:
            raise ValueError("旧版 .doc 二进制格式无法直接解析，请先另存为 .docx")
    except Exception as e:  # 解析失败如实记录，不硬凑
        rec["status"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["title"] = title_from_filename(path)
        rec["author"] = author_from_filename(path)
        return rec
    rec["text"] = text
    rec["n_chars"] = len(text)
    title, author = guess_title_author(text, path)
    rec["title"] = title
    rec["author"] = author
    if rec["n_chars"] < 50:
        rec["status"] = "failed"
        rec["error"] = "提取到的正文不足 50 字（可能是扫描版 PDF，需要先做 OCR）"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(args.input_dir).expanduser().resolve()
    if not root.is_dir():
        print(f"文件夹不存在：{root}", file=sys.stderr)
        return 1
    files = scan_files(root)
    records = [parse_file(p, root) for p in files]
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    finally:
        if args.out:
            out.close()
    ok = sum(1 for r in records if r["status"] == "ok")
    print(f"共发现 {len(records)} 篇，解析成功 {ok} 篇，失败 {len(records) - ok} 篇",
          file=sys.stderr)
    for r in records:
        if r["status"] != "ok":
            print(f"  失败：{r['rel_path']}｜{r['error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
