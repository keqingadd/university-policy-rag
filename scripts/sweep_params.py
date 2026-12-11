"""参数扫描：mode / RRF k / top_k 对检索质量与延迟的影响。

用法：
    python scripts/sweep_params.py                 # 默认扫全部
    python scripts/sweep_params.py --quick         # 只扫 hybrid 的 RRF k（top_k=5）
    python scripts/sweep_params.py --out reports/param_sweep

输出 reports/param_sweep.json 与 reports/param_sweep.md。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embedder import load_embedder  # noqa: E402
from src.index import RagIndex  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_point(index: RagIndex, questions: list[dict], embedder, mode: str, rrf_k: int, top_k: int) -> dict:
    ranks: list[int | None] = []
    latencies = []
    for q in questions:
        started = time.perf_counter()
        results = index.search(q["question"], top_k=top_k, mode=mode, embedder=embedder, rrf_k=rrf_k)
        latencies.append((time.perf_counter() - started) * 1000)
        rank = None
        for i, r in enumerate(results, start=1):
            if r["chunk"].doc_id == q["gold_doc"]:
                rank = i
                break
        ranks.append(rank)
    n = len(questions)
    hit_at = lambda k: round(sum(1 for r in ranks if r is not None and r <= k) / n, 4)  # noqa: E731
    return {
        "mode": mode,
        "rrf_k": rrf_k if mode == "hybrid" else None,
        "top_k": top_k,
        "n": n,
        "hit@1": hit_at(1),
        "hit@3": hit_at(3),
        "hit@5": hit_at(5),
        "hit@top": hit_at(top_k),
        "mrr": round(sum(1.0 / r if r else 0.0 for r in ranks) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
    }


def render_markdown(points: list[dict], n_chunks: int | None = None) -> str:
    chunks = f"{n_chunks} 个切片" if n_chunks else "当前索引切片"
    lines = [
        "# 检索参数扫描报告",
        "",
        f"语料：6 份高校学生政策文件（{chunks}）；问题集：data/eval/questions.jsonl（10 条，每条标注 gold_doc）。",
        "指标是 gold_doc 出现在结果前 k 条的比例；MRR 为正确答案排名倒数的均值。",
        "",
        "## 1. 融合策略与 RRF k（top_k = 5）",
        "",
        "| mode | RRF k | hit@1 | hit@3 | hit@5 | MRR | 平均检索 ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    fusion: dict[tuple, dict] = {}
    for p in points:
        if p["top_k"] == 5:
            fusion[(p["mode"], p["rrf_k"])] = p
    for (mode, rrf_k), p in fusion.items():
        k = "—" if rrf_k is None else rrf_k
        lines.append(
            "| %s | %s | %.2f%% | %.2f%% | %.2f%% | %.3f | %s |"
            % (mode, k, 100 * p["hit@1"], 100 * p["hit@3"], 100 * p["hit@5"], p["mrr"], p["avg_latency_ms"])
        )
    lines += [
        "",
        "## 2. 返回条数 top_k（hybrid，RRF k = 60）",
        "",
        "| top_k | 命中率 | MRR | 平均检索 ms |",
        "| --- | --- | --- | --- |",
    ]
    by_topk: dict[int, dict] = {}
    for p in points:
        if p["mode"] == "hybrid" and p["rrf_k"] == 60:
            by_topk[p["top_k"]] = p
    for top_k in sorted(by_topk):
        p = by_topk[top_k]
        lines.append("| %d | %.2f%% | %.3f | %s |" % (top_k, 100 * p["hit@top"], p["mrr"], p["avg_latency_ms"]))
    return chr(10).join(lines) + chr(10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(ROOT / "data" / "index"))
    ap.add_argument("--eval", default=str(ROOT / "data" / "eval" / "questions.jsonl"))
    ap.add_argument("--rrf-ks", default="10,30,60,100,200")
    ap.add_argument("--modes", default="hybrid,bm25,vector")
    ap.add_argument("--top-ks", default="1,3,5,8,10")
    ap.add_argument("--quick", action="store_true", help="只扫 hybrid 的 RRF k（top_k=5）")
    ap.add_argument("--out", default=str(ROOT / "reports" / "param_sweep"))
    args = ap.parse_args()

    index = RagIndex.load(Path(args.index))
    embedder = load_embedder()
    questions = load_questions(Path(args.eval))
    rrf_ks = [int(x) for x in args.rrf_ks.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    top_ks = [int(x) for x in args.top_ks.split(",") if x.strip()]
    if args.quick:
        modes, top_ks = ["hybrid"], [5]

    points: list[dict] = []
    for mode in modes:
        ks = rrf_ks if mode == "hybrid" else [60]
        for rrf_k in ks:
            p = run_point(index, questions, embedder, mode, rrf_k, 5)
            points.append(p)
            print("%-7s rrf_k=%-4d top_k=5 -> hit@1=%.2f%% mrr=%.3f" % (mode, rrf_k, 100 * p["hit@1"], p["mrr"]))
    if not args.quick:
        for top_k in top_ks:
            p = run_point(index, questions, embedder, "hybrid", 60, top_k)
            points.append(p)
            print("hybrid  rrf_k=60   top_k=%-2d -> mrr=%.3f lat=%sms" % (top_k, p["mrr"], p["avg_latency_ms"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"points": points}, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(points, len(index.chunks)), encoding="utf-8")
    print("written: %s / %s" % (out.with_suffix(".json"), out.with_suffix(".md")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
