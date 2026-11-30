"""答案质量评测：不只看检索命中，还看「答出来的句子是否包含标准答案」以及引用是否可追溯。

三类标注（data/eval/answer_eval.jsonl）：
- answer：库里有明确答案，gold_key 是答案里必须出现的字符串；
- refuse：库里没有答案，正确行为是拒答（不编造）；
- conflict：多份文档冲突时，应引用较新的那份（本数据集用 note 字段说明）。

指标：
- doc_hit      检索到的上下文中是否包含 gold_doc；
- evidence_hit gold_doc 的上下文摘录里是否出现 gold_key（证明证据确实被带进提示词）；
- answer_hit  最终答案文本里是否出现 gold_key（有 LLM 时是生成结果，无 LLM 时是抽取式摘录）；
- support_rate 在 answer_hit 的样本里，gold_doc 同时被检索到的比例（答案有据可查）；
- refuse_ok    拒答题：没有检索到 gold 文档，且答案明确说明没找到。

用法：
    python scripts/eval_answer.py --top-k 3
    python scripts/eval_answer.py --top-k 3 --mode bm25 --out reports/answer_eval_bm25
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

from src.index import RagIndex  # noqa: E402
from src.pipeline import RagPipeline  # noqa: E402

REFUSE_MARKERS = ("没有检索到", "无法确定", "未找到", "没有找到")


def normalize(text: str) -> str:
    """去掉空白并统一全角字符，避免「16 000」这类排版差异影响子串匹配。"""
    table = {ord(c): ord(c) - 0xFEE0 for c in "０１２３４５６７８９％"}
    table[ord("　")] = None
    return (text or "").translate(table).replace(" ", "").replace(chr(10), "")


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def evaluate(pipeline: RagPipeline, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        started = time.perf_counter()
        result = pipeline.ask(case["question"])
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        contexts = result["contexts"]
        doc_ids = [c["doc_id"] for c in contexts]
        gold_doc = case.get("gold_doc")
        gold_key = case.get("gold_key") or ""
        answer = result["answer"]

        if case.get("expect") == "refuse":
            doc_hit = bool(gold_doc and gold_doc in doc_ids)
            refuse_ok = (not doc_hit) and any(m in answer for m in REFUSE_MARKERS)
            rows.append(
                {
                    "question": case["question"],
                    "expect": "refuse",
                    "doc_hit": doc_hit,
                    "evidence_hit": None,
                    "answer_hit": None,
                    "refuse_ok": refuse_ok,
                    "top1_doc": doc_ids[0] if doc_ids else None,
                    "latency_ms": elapsed_ms,
                    "answer": answer,
                }
            )
            continue

        doc_hit = gold_doc in doc_ids
        snippet_text = normalize("".join(c["snippet"] for c in contexts if c["doc_id"] == gold_doc))
        evidence_hit = normalize(gold_key) in snippet_text
        answer_hit = normalize(gold_key) in normalize(answer)
        rows.append(
            {
                "question": case["question"],
                "expect": "answer",
                "gold_doc": gold_doc,
                "gold_key": gold_key,
                "doc_hit": doc_hit,
                "evidence_hit": evidence_hit,
                "answer_hit": answer_hit,
                "refuse_ok": None,
                "top1_doc": doc_ids[0] if doc_ids else None,
                "latency_ms": elapsed_ms,
                "answer": answer,
            }
        )

    answer_rows = [r for r in rows if r["expect"] == "answer"]
    refuse_rows = [r for r in rows if r["expect"] == "refuse"]
    n_answer = len(answer_rows)
    n_refuse = len(refuse_rows)
    n_answer_hit = sum(1 for r in answer_rows if r["answer_hit"])
    n_hit_and_cited = sum(1 for r in answer_rows if r["answer_hit"] and r["doc_hit"])
    summary = {
        "n_cases": len(rows),
        "n_answer": n_answer,
        "n_refuse": n_refuse,
        "doc_hit_rate": round(sum(1 for r in answer_rows if r["doc_hit"]) / n_answer, 4) if n_answer else None,
        "evidence_hit_rate": round(sum(1 for r in answer_rows if r["evidence_hit"]) / n_answer, 4) if n_answer else None,
        "answer_hit_rate": round(n_answer_hit / n_answer, 4) if n_answer else None,
        "support_rate": round(n_hit_and_cited / n_answer_hit, 4) if n_answer_hit else None,
        "refuse_ok_rate": round(sum(1 for r in refuse_rows if r["refuse_ok"]) / n_refuse, 4) if n_refuse else None,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1) if rows else None,
        "top_k": pipeline.top_k,
        "mode": pipeline.mode,
        "rrf_k": pipeline.rrf_k,
        "min_bm25": pipeline.min_bm25,
        "used_llm": all(not r["answer"].startswith("（当前未配置大模型") for r in rows),
    }
    return {"summary": summary, "rows": rows}


def render_markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# 答案质量评测报告",
        "",
        "- 用例数：%d（可答题 %d / 拒答题 %d）" % (s["n_cases"], s["n_answer"], s["n_refuse"]),
        "- 检索参数：top_k=%d，mode=%s，rrf_k=%d，min_bm25=%.1f%s"
        % (s["top_k"], s["mode"], s["rrf_k"], s["min_bm25"], "，后端=LLM" if s["used_llm"] else "，后端=抽取式（未配置 LLM API Key）"),
        "",
        "| 指标 | 数值 | 含义 |",
        "| --- | --- | --- |",
        "| 文档命中率 doc_hit | %.2f%% | top_k 上下文里包含标准答案所在文档 |" % (100 * s["doc_hit_rate"]),
        "| 证据命中率 evidence_hit | %.2f%% | 正确文档的摘录句里出现了标准答案关键词 |" % (100 * s["evidence_hit_rate"]),
        "| 答案命中率 answer_hit | %.2f%% | 最终答案文本包含标准答案关键词 |" % (100 * s["answer_hit_rate"]),
        "| 引用支撑率 support | %.2f%% | 在答对的样本里，来源文档同时被检索到（答案有据可查） |" % (100 * s["support_rate"]),
        "| 拒答正确率 refuse_ok | %.2f%% | 库外问题明确说明没找到，而不是编造 |" % (100 * s["refuse_ok_rate"]),
        "| 平均响应时间 | %s ms | 端到端（检索 + 摘录） |" % s["avg_latency_ms"],
        "",
        "## 逐条结果",
        "",
        "| # | 问题 | 期望 | 文档 | 证据 | 答案 | 拒答 | 延迟 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    mark = {True: "✅", False: "❌", None: "—"}
    for i, r in enumerate(result["rows"], start=1):
        q = r["question"][:34]
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s | %s |"
            % (i, q, r["expect"], mark[r["doc_hit"]], mark[r["evidence_hit"]], mark[r["answer_hit"]], mark[r["refuse_ok"]], r["latency_ms"])
        )
    missing = [r for r in result["rows"] if r["expect"] == "answer" and not r["answer_hit"]]
    if missing:
        lines += ["", "## 未命中的用例（答案里没出现标准答案关键词）", ""]
        for r in missing:
            lines.append("- **%s**（标准答案关键词 %s，标准文档 %s）" % (r["question"], r["gold_key"], r["gold_doc"]))
            lines.append("  - 实际答案：%s" % r["answer"][:160].replace(chr(10), " "))
    return chr(10).join(lines) + chr(10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(ROOT / "data" / "index"))
    ap.add_argument("--eval", default=str(ROOT / "data" / "eval" / "answer_eval.jsonl"))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--min-bm25", type=float, default=0.0, help="低置信拒答阈值，0 表示关闭（默认）")
    ap.add_argument("--out", default=str(ROOT / "reports" / "answer_eval"))
    args = ap.parse_args()

    index = RagIndex.load(Path(args.index))
    pipeline = RagPipeline(index, top_k=args.top_k, mode=args.mode, rrf_k=args.rrf_k, min_bm25=args.min_bm25)
    result = evaluate(pipeline, load_cases(Path(args.eval)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(result), encoding="utf-8")
    s = result["summary"]
    pct = lambda v: "n/a" if v is None else "%.2f%%" % (100 * v)
    print(
        "cases=%d doc_hit=%s evidence=%s answer=%s support=%s refuse=%s avg=%sms"
        % (
            s["n_cases"],
            pct(s["doc_hit_rate"]),
            pct(s["evidence_hit_rate"]),
            pct(s["answer_hit_rate"]),
            pct(s["support_rate"]),
            pct(s["refuse_ok_rate"]),
            s["avg_latency_ms"],
        )
    )
    print("written: %s / %s" % (out.with_suffix(".json"), out.with_suffix(".md")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
