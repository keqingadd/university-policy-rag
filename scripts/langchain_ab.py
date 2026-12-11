"""A/B：手写管线 vs LangChain 版，同一语料、同一批题、同一 top_k。

只测检索层（默认）：Hit@1/3/5、MRR、每次检索延迟中位数。
加 --gen 另测生成层（需要本地 ollama 常驻）：同一 SYSTEM_PROMPT、同一模型，
对比手写 ask()（含句级重排与门控）与 LCEL 链的端到端耗时。

用法：
    PYTHONUTF8=1 python scripts/langchain_ab.py --repeat 5
    PYTHONUTF8=1 LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_API_KEY=ollama LLM_MODEL=qwen3:14b-q4_K_M LLM_THINK=0 python scripts/langchain_ab.py --gen
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.index import RagIndex  # noqa: E402
from src.langchain_rag import LangChainRag  # noqa: E402
from src.pipeline import RagPipeline  # noqa: E402

QUESTIONS = ["data/eval/questions.jsonl", "data/eval/paraphrase.jsonl"]


def load_cases(paths: list[str]) -> list[dict]:
    cases: list[dict] = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def rank_of(doc_ids: list[str], gold: str) -> int | None:
    return doc_ids.index(gold) + 1 if gold and gold in doc_ids else None


def score(ranks: list[int | None]) -> tuple[dict[int, float], float]:
    n = max(len(ranks), 1)
    hit = {k: sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5)}
    mrr = sum(1.0 / r for r in ranks if r) / n
    return hit, mrr


def timed(fn, repeat: int):
    times = []
    last = None
    for _ in range(repeat):
        started = time.perf_counter()
        last = fn()
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))]
    return last, statistics.median(times), p95


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--gen", action="store_true", help="另跑生成 A/B（需要本地 ollama）")
    ap.add_argument("--gen-n", type=int, default=3)
    ap.add_argument("--out", default="reports/langchain_ab.md")
    args = ap.parse_args()

    cases = load_cases(QUESTIONS)
    started = time.perf_counter()
    index = RagIndex.load(args.index)
    load_ms = round((time.perf_counter() - started) * 1000, 2)

    started = time.perf_counter()
    lc = LangChainRag(index)
    build_ms = round((time.perf_counter() - started) * 1000, 2)
    pipe = RagPipeline(index)

    rows = []
    hand_ranks: list[int | None] = []
    lc_ranks: list[int | None] = []
    hand_times: list[float] = []
    lc_times: list[float] = []
    for case in cases:
        q = case["question"]
        gold = case.get("gold_doc", "")
        res_h, med_h, _ = timed(lambda: index.search(q, top_k=args.top_k, mode="hybrid"), args.repeat)
        hand_ids = [r["chunk"].doc_id for r in res_h]
        res_l, med_l, _ = timed(lambda: lc.search(q, top_k=args.top_k), args.repeat)
        lc_ids = [str(d.metadata.get("doc_id")) for d in res_l]
        hr, lr = rank_of(hand_ids, gold), rank_of(lc_ids, gold)
        hand_ranks.append(hr)
        lc_ranks.append(lr)
        hand_times.append(med_h)
        lc_times.append(med_l)
        rows.append((q, gold, hr, lr, round(med_h, 2), round(med_l, 2)))

    h_hit, h_mrr = score(hand_ranks)
    l_hit, l_mrr = score(lc_ranks)

    gen_rows: list[tuple[str, float, float, int, int]] = []
    if args.gen:
        for case in cases[: args.gen_n]:
            q = case["question"]
            t0 = time.perf_counter()
            pipe.ask(q)
            hand_total = round((time.perf_counter() - t0) * 1000, 1)
            t0 = time.perf_counter()
            out = lc.answer(q)
            lc_total = round((time.perf_counter() - t0) * 1000, 1)
            gen_rows.append((q, hand_total, lc_total, len(out["answer"]), len(out["docs"])))

    lines = [
        "# 手写管线 vs LangChain 版：A/B 对照",
        "",
        f"- 语料：data/index（{len(index.chunks)} 个切片，embedder={index.embedder_name}，dim={index.dim}）",
        f"- 题量：{len(cases)}（data/eval/questions.jsonl 10 + paraphrase.jsonl 6）",
        f"- 参数：top_k={args.top_k}，候选 30，RRF c=60，两路等权",
        f"- 重复：每题每版测 {args.repeat} 次取中位数；延迟单位 ms",
        "",
        "## 1. 检索指标（同一 gold_doc 判定）",
        "",
        "| 指标 | 手写管线 | LangChain 版 |",
        "| --- | --- | --- |",
        f"| Hit@1 | {h_hit[1]:.1%} | {l_hit[1]:.1%} |",
        f"| Hit@3 | {h_hit[3]:.1%} | {l_hit[3]:.1%} |",
        f"| Hit@5 | {h_hit[5]:.1%} | {l_hit[5]:.1%} |",
        f"| MRR | {h_mrr:.4f} | {l_mrr:.4f} |",
        "",
        "## 2. 延迟与启动成本",
        "",
        "| 指标 | 手写管线 | LangChain 版 |",
        "| --- | --- | --- |",
        f"| 索引加载 | {load_ms} ms | {load_ms} ms（共用） |",
        f"| 管线构造 | 近 0 ms（懒加载） | {build_ms} ms（Document 包装 + 全量 embed + 两路建索引） |",
        f"| 单题检索中位数 | {statistics.median(hand_times):.2f} ms | {statistics.median(lc_times):.2f} ms |",
        f"| 单题检索平均 | {statistics.mean(hand_times):.2f} ms | {statistics.mean(lc_times):.2f} ms |",
        "",
        "## 3. 逐题名次（空 = 前 5 没命中）",
        "",
        "| # | 问题 | 期望文档 | 手写 | LangChain | 手写 ms | LC ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, (q, gold, hr, lr, mh, ml) in enumerate(rows, start=1):
        lines.append(
            f"| {i} | {q} | {Path(gold).name} | {hr or '-'} | {lr or '-'} | {mh} | {ml} |"
        )

    if gen_rows:
        lines += [
            "",
            "## 4. 生成层 A/B（同一模型、同一 SYSTEM_PROMPT、顺序执行）",
            "",
            "| 问题 | 手写 ask() 端到端 ms | LCEL 链端到端 ms | 答案字数 | 上下文条数 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for q, ht, lt, n_ans, n_docs in gen_rows:
            lines.append(f"| {q} | {ht} | {lt} | {n_ans} | {n_docs} |")
        lines += [
            "",
            "注：生成延迟受模型显存换入与并发影响，单次测量只作量级参考；"
            "手写 ask() 含句级重排与相关性门控，LCEL 链只做检索 + 生成。",
        ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nwritten -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
