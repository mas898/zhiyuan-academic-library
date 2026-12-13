#!/usr/bin/env python3
"""命令行检索入口：在建好的库里按语义找原文片段，输出带出处的 top 片段。

逻辑与区域经济库 kb_server 的 search_kb 一致：向量内积排序，
参考文献类片段默认排除（--include-refs 可放开）。

用法：
  python search_library.py <库目录> "要查的问题" [--k 6] [--author 姓名] [--include-refs]
查不到（库为空或无符合条件片段）时明确输出说明，不编造。

参数：位置参数依次为库目录路径、查询文本；--k 为返回片段数，
  --author 按作者过滤，--include-refs 包含参考文献类片段。
退出码：0＝检索完成（包括库为空、无命中，均有文字说明）；1＝库目录未建好（缺 chunks.jsonl）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kb_common as kb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_dir")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--author", default="")
    ap.add_argument("--include-refs", action="store_true")
    args = ap.parse_args()

    lib = Path(args.lib_dir).expanduser().resolve()
    chunks_f = lib / "chunks.jsonl"
    if not chunks_f.exists():
        print(f"错误：{lib} 里没有 chunks.jsonl，这个库还没建好。")
        return 1
    rows = [json.loads(l) for l in chunks_f.open(encoding="utf-8")]
    if not rows:
        print("知识库是空的，没有可检索的片段。")
        return 0
    emb = np.load(lib / "embeddings.npy")
    model_name = (lib / "model.txt").read_text(encoding="utf-8").strip()

    enc = kb.make_query_encoder(model_name)
    qv = np.array(enc(args.query), dtype="float32")
    qv /= np.linalg.norm(qv) + 1e-12

    mask = np.array([
        (args.include_refs or not r.get("is_ref"))
        and (not args.author or r.get("author") == args.author)
        for r in rows
    ])
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        print("知识库中没有符合条件的片段。")
        return 0
    scores = emb[idxs] @ qv
    top = np.argsort(-scores)[: max(1, min(args.k, 12))]
    out = []
    for rank, t in enumerate(top, 1):
        r = rows[idxs[t]]
        out.append(
            f"[{rank}] 片段编号 {r['chunk_id']}｜相似度 {scores[t]:.3f}｜出处：{kb.source_of(r)}\n{r['text']}"
        )
    print("\n\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
