#!/usr/bin/env python3
"""自检：逐项检查运行环境，输出通过 / 不通过，最后给结论。

检查项：Python 版本、依赖（numpy、fastembed、pypdf、python-docx）是否可导入、
向量模型缓存是否已下载、目标目录是否可写。

用法：
  python doctor.py [--dir 要检查可写性的目录，默认当前目录]
参数：--dir 为可选的目标目录，仅用于检查该目录是否可写。
退出码：全部通过为 0，任一不通过为 1。
"""
import argparse
import importlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kb_common as kb

results = []


def check(name, ok, detail=""):
    results.append(ok)
    mark = "通过" if ok else "不通过"
    line = f"[{mark}] {name}"
    if detail:
        line += f"｜{detail}"
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    args = ap.parse_args()

    v = sys.version_info
    check("Python 版本", v >= (3, 9), f"当前 {v.major}.{v.minor}.{v.micro}，需要 3.9 以上")

    for mod, label in (("numpy", "numpy"), ("fastembed", "fastembed"),
                       ("pypdf", "pypdf（PDF 解析）"), ("docx", "python-docx（Word 解析）")):
        try:
            m = importlib.import_module(mod)
            check(f"依赖 {label}", True, f"版本 {getattr(m, '__version__', '未知')}")
        except Exception as e:
            check(f"依赖 {label}", False, f"导入失败：{e}")

    cache = kb.MODEL_CACHE
    model_files = list(cache.rglob("*.onnx")) if cache.exists() else []
    if model_files:
        check("向量模型缓存", True, f"{kb.DEFAULT_MODEL} 已在 {cache}")
    else:
        check("向量模型缓存", False,
              f"{cache} 里还没有 {kb.DEFAULT_MODEL}，首次建库时会自动联网下载（约 100MB）")

    target = Path(args.dir).expanduser().resolve()
    try:
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, delete=True) as fh:
            fh.write(b"ok")
        check("目标目录可写", True, str(target))
    except Exception as e:
        check("目标目录可写", False, f"{target}｜{e}")

    n_ok = sum(results)
    print(f"结论：{n_ok}/{len(results)} 项通过")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
