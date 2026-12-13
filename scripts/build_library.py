#!/usr/bin/env python3
"""把一个文献文件夹建成可检索的本地知识库（或增量更新已有库）。

流程：扫描文件夹 → 按文件哈希与库内 state.json 对比 → 只解析新增/变更文件
→ 切分（目标 700 字、上限 950 字、重叠 100 字）→ 参考文献标记
→ fastembed 向量化 → 合并写出 chunks.jsonl + embeddings.npy + manifest.json。
源文件被删时，其片段会从库里一并移除。

免费版限制：全库最多 200 篇文档，超出直接报错，不静默截断。

用法：
  python build_library.py <文献文件夹> <库目录> [--model BAAI/bge-small-zh-v1.5] [--limit 200]

参数：位置参数依次为文献文件夹路径、库目录路径；--model 指定向量模型，
  --limit 为文档数上限（免费版 200）。
退出码：0＝建库或增量更新完成；1＝文献文件夹不存在；2＝文档数超过上限（未做任何处理）。
幂等：脚本按文件哈希增量处理，同一命令可安全重复运行、失败后可直接重试。
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kb_common as kb
import parse_docs


def doc_id_of(rel_path: str) -> str:
    return "d" + hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:12]


def load_state(lib: Path) -> dict:
    f = lib / "state.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"files": {}}


def rebuild_combined(lib: Path, state: dict, model: str):
    """按 state 里保留的文件顺序合并各篇的片段与向量，写出库级文件。"""
    docs_dir = lib / "docs"
    all_chunks = []
    emb_parts = []
    manifest_docs = []
    for rel in sorted(state["files"]):
        info = state["files"][rel]
        did = info["doc_id"]
        rows = [json.loads(l) for l in (docs_dir / f"{did}.chunks.jsonl").open(encoding="utf-8")]
        vecs = np.load(docs_dir / f"{did}.npy")
        assert len(rows) == vecs.shape[0], f"{rel} 片段数与向量数不一致"
        all_chunks.extend(rows)
        emb_parts.append(vecs)
        manifest_docs.append({
            "title": info["title"], "author": info["author"],
            "source_file": rel, "sha256": info["sha256"],
            "n_chunks": len(rows),
        })
    for i, c in enumerate(all_chunks):
        c["chunk_id"] = i
    with (lib / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    emb = (np.concatenate(emb_parts).astype("float32") if emb_parts
           else np.zeros((0, 512), dtype="float32"))
    np.save(lib / "embeddings.npy", emb)
    (lib / "model.txt").write_text(model, encoding="utf-8")
    manifest = {
        "model": model,
        "n_docs": len(manifest_docs),
        "n_chunks": len(all_chunks),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "docs": manifest_docs,
    }
    (lib / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("lib_dir")
    ap.add_argument("--model", default=kb.DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=200, help="免费版文档数上限")
    args = ap.parse_args()

    root = Path(args.input_dir).expanduser().resolve()
    lib = Path(args.lib_dir).expanduser().resolve()
    if not root.is_dir():
        print(f"错误：文献文件夹不存在：{root}")
        return 1
    docs_dir = lib / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(lib)
    old_files = dict(state.get("files", {}))

    disk_files = parse_docs.scan_files(root)
    disk_map = {}
    for p in disk_files:
        rel = str(p.relative_to(root))
        disk_map[rel] = (p, parse_docs.sha256_of(p))

    # 免费版上限：按更新后将保留的文档总数判断，超限在做任何重活之前报错
    if len(disk_map) > args.limit:
        print(f"错误：文件夹里有 {len(disk_map)} 篇文档，超过免费版上限 {args.limit} 篇。"
              f"请减少篇数，或升级到不限量的版本。")
        return 2

    to_process, skipped, removed = [], 0, []
    for rel, (p, h) in disk_map.items():
        old = old_files.get(rel)
        if old and old["sha256"] == h:
            skipped += 1
        else:
            to_process.append((rel, p, h))
    for rel in old_files:
        if rel not in disk_map:
            removed.append(rel)

    encoder = None
    n_new = n_changed = 0
    failures = []
    for rel, p, h in to_process:
        changed = rel in old_files
        rec = parse_docs.parse_file(p, root)
        did = doc_id_of(rel)
        if rec["status"] != "ok":
            failures.append((rel, rec["error"]))
            # 解析失败不入新库；若是变更文件，旧版本片段保留不动
            if not changed:
                continue
            else:
                continue
        meta = {"collection": "文献", "author": rec["author"], "title": rec["title"],
                "doc_id": did, "source_file": rel}
        chunks = kb.chunk_paragraphs(kb.paras_of(rec["text"]), meta)
        for c in chunks:
            c["is_ref"] = kb.is_ref(c["text"])
        if encoder is None:
            encoder = kb.make_encoder(args.model)
        vecs = np.array(encoder([c["text"] for c in chunks], 64), dtype="float32")
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        with (docs_dir / f"{did}.chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(docs_dir / f"{did}.npy", vecs)
        state.setdefault("files", {})[rel] = {
            "sha256": h, "doc_id": did,
            "title": rec["title"], "author": rec["author"],
        }
        if changed:
            n_changed += 1
        else:
            n_new += 1
        print(f"已处理：{rel}｜《{rec['title']}》｜{len(chunks)} 片")

    for rel in removed:
        did = old_files[rel]["doc_id"]
        for suffix in (".chunks.jsonl", ".npy"):
            f = docs_dir / f"{did}{suffix}"
            if f.exists():
                f.unlink()
        state["files"].pop(rel, None)
        print(f"已移除（源文件已删除）：{rel}")

    (lib / "state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = rebuild_combined(lib, state, args.model)

    print(f"完成：新增 {n_new} 篇，变更 {n_changed} 篇，未变更跳过 {skipped} 篇，"
          f"移除 {len(removed)} 篇，解析失败 {len(failures)} 篇")
    for rel, err in failures:
        print(f"  解析失败：{rel}｜{err}")
    print(f"库内共 {manifest['n_docs']} 篇、{manifest['n_chunks']} 个片段，位置：{lib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
