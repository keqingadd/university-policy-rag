"""RAG 主流程：检索 -> 句级重排 -> 拼上下文 -> 生成（无 API Key 时降级抽取式）。"""
from __future__ import annotations

import os
import re
import time

from . import llm
from .embedder import load_embedder
from .index import RagIndex
from .query import expand
from .text import tokenize

SYSTEM_PROMPT = (
    "你是一名严谨的高校政策助手。只能依据【参考资料】回答，不得编造。"
    "回答时用 [1][2] 这样的编号标注引用来源；如果资料不足以回答，直接说明"
    "“根据现有资料无法确定”，并指出还缺什么信息。用简体中文回答，控制在 300 字以内。"
    "【分档规则】同一项政策如果分“本专科生”和“研究生”两档，必须先答本专科生（对象、金额、名额/比例），"
    "再单独答研究生一档，每档都标清适用对象；资料只覆盖其中一档时，就只答那一档并说明另一档未收录，"
    "绝不允许把两档的数字混在一起，也不允许用一档的数字去回答另一档。"
    "被问到金额、名额、比例、期限这类数字时，必须照抄资料里的确切数字并注明是哪一档。"
)

# 相关性门控：检索回来的片段是否真的能回答这个问题。
# 只靠 BM25 分数分不开「问题很宽泛」和「问法口语」——实测「大学生如何正确成长」
# 最高分 8.6，而正常问题「考试作弊怎么处理」也有 8.7，任何阈值都会误伤。
# 所以让模型对着前 3 条片段做一次二分类（只输出 YES/NO，约 0.2~0.4 s），
# 判 NO 就直接给引导话术，不硬编、不硬引。
GATE_PROMPT = (
    "你是高校政策问答系统的相关性判定器。给你一个问题和检索到的资料片段，"
    "判断资料里是否包含能【直接】回答该问题的具体规定：明确的条件、金额、名额、比例、数字、时限、流程或结论。"
    "如果资料只是泛泛提到相关词、需要用户自己再去别处找答案、或者问题本身太宽泛没有对应条款，"
    "一律判 NO。只输出 YES 或 NO，不要任何解释。"
)

GUIDANCE_ANSWER = (
    "这个问题不在知识库覆盖范围内。\n"
    "我依据的是 6 份高校学生事务政策原文：家庭经济困难学生认定、国家奖助学金、"
    "勤工助学、助学贷款、学籍管理与纪律处分。\n"
    "把问题落到具体条款上更好回答，例如：\n"
    "• 家庭经济困难学生认定多久评一次？\n"
    "• 勤工助学每周最多多少小时？\n"
    "• 国家助学贷款一年能贷多少？"
)


def _gate_on() -> bool:
    return os.environ.get("RAG_GATE", "1").strip().lower() not in ("0", "false", "no", "off")


def _gate_low() -> float:
    """词面证据低于这个分：几乎不沾边，直接拒答，不花模型时间。"""
    try:
        return float(os.environ.get("RAG_GATE_LOW", "5"))
    except ValueError:
        return 5.0


def _gate_high() -> float:
    """词面证据高于这个分：条款命中已经足够明确，跳过模型判定（省 1–4 秒）。"""
    try:
        return float(os.environ.get("RAG_GATE_HIGH", "12"))
    except ValueError:
        return 12.0


def judge_answerable(question: str, hits: list[dict], best_bm25: float) -> bool:
    """三档判定：词面强命中直接放行；几乎不沾边直接拒答；中间灰区才请模型判。

    纯阈值判不了灰区（「考试作弊怎么处理」8.7 与「大学生如何正确成长」8.5 几乎同分），
    纯模型判又要为每个问题多花 1–4 秒。两段阈值夹住灰区，两边都省掉。
    """
    if not hits:
        return False
    if not _gate_on():
        return True
    if best_bm25 >= _gate_high():
        return True
    if best_bm25 < _gate_low():
        return False
    return gate_answers(question, hits)


def gate_answers(question: str, hits: list[dict], snippets: int = 4) -> bool:
    """判断题：资料能否直接回答问题。接口不可用时放行（不阻断正常问答）。"""
    if not hits:
        return False
    if not llm.is_configured():
        return True
    lines = []
    for i, h in enumerate(hits[:snippets], start=1):
        text = (h["chunk"].text or "").replace("\n", " ")[:300]
        lines.append(f"[{i}] {text}")
    payload = f"【问题】{question}\n\n【资料】\n" + "\n".join(lines) + "\n\n资料能直接回答该问题吗？只回 YES 或 NO。"
    try:
        verdict = llm.chat(
            [{"role": "system", "content": GATE_PROMPT}, {"role": "user", "content": payload}],
            temperature=0.0,
            max_tokens=8,
            timeout=20,
        )
    except Exception:
        return True
    return "YES" in (verdict or "").upper()


_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")

# 同一问题的答案缓存：演示时反复点「示例问题」不必再等一次生成。
_CACHE: dict[tuple, dict] = {}
_CACHE_MAX = 128


def _cache_on() -> bool:
    return os.environ.get("RAG_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]


def usable_sentences(text: str) -> list[str]:
    """可用于摘录的句子：去掉标题行、章节名和过短的句子。"""
    out = []
    for s in split_sentences(text):
        s = s.strip().lstrip("#").strip()
        if len(s) < 12:
            continue
        if re.match(r"^第[一二三四五六七八九十百]+[章节条]", s) and len(s) < 20:
            continue
        out.append(s)
    return out or split_sentences(text)


def best_snippet(text: str, question: str, max_len: int = 180) -> str:
    """在切片里挑与问题最相关的一句，避免摘录总是从切片开头截。"""
    sentences = usable_sentences(text)
    if not sentences:
        return (text or "").strip()[:max_len]
    q_tokens = set(tokenize(expand(question)))
    best = max(sentences, key=lambda s: len(q_tokens & set(tokenize(s))))
    if len(best) > max_len:
        best = best[:max_len] + "…"
    return best


def rerank_by_sentence(hits: list[dict], question: str, top_k: int, idf: dict[str, float]) -> list[dict]:
    """切片级重排：用“整个切片（标题 + 正文）的 IDF 加权词重合度”重排候选。

    政策文本里“名额”“12万名”“6000 元”这类词区分度很高，用 IDF 加权能压过
    “每生每年”“万元”这种到处都有的词。刻意对整个切片取词集合而不是只取最佳句：
    同一政策的条目常常把“对象”写在开头、“名额及标准”写在后面，只取最佳句时
    “本专科生国家奖学金（12 万名 / 1 万元）”会因为开头句不含“名额”而被研究生
    那一档挤掉——两档必须同时进上下文，才能分档作答。
    """
    q_tokens = set(tokenize(expand(question)))
    scored = []
    for h in hits:
        text = h["chunk"].text or ""
        weight = sum(idf.get(t, 0.0) for t in q_tokens & set(tokenize(text)))
        scored.append((weight, -h["rank"], h))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [h for _, _, h in scored[:top_k]]


def build_prompt(question: str, hits: list[dict]) -> str:
    lines = [f"【问题】{question}", "", "【参考资料】"]
    for i, hit in enumerate(hits, start=1):
        chunk = hit["chunk"]
        lines.append(f"[{i}] 来源：{chunk.doc_id}（块 {chunk.index}）")
        lines.append(chunk.text)
        lines.append("")
    lines.append("请依据以上资料作答，并标注引用编号。")
    return "\n".join(lines)


def extractive_answer(question: str, hits: list[dict], limit: int = 3) -> str:
    if not hits:
        return "没有检索到相关资料，建议换个问法，或把相关文档加入知识库。"
    parts = []
    for i, hit in enumerate(hits[:limit], start=1):
        chunk = hit["chunk"]
        parts.append(f"[{i}] {best_snippet(chunk.text, question)}（来源：{chunk.doc_id}）")
    return "（当前未配置大模型 API，以下为检索到的原文摘录）\n" + "\n".join(parts)


class RagPipeline:
    def __init__(
        self,
        index: RagIndex,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        min_bm25: float = 0.0,
    ) -> None:
        self.index = index
        self.top_k = top_k
        self.mode = mode
        self.rrf_k = rrf_k
        # 低置信拒答阈值（默认 0 = 关闭）：候选里最高 BM25 分低于它就判定
        # 「知识库没有相关条款」，直接返回拒答文案而不给摘录。
        # 实测（见 reports/answer_eval*）：取 20 时 30 条评测里 3 条库外问题全部拒答，
        # 但同一语料上另外 11 条正常问题里有 2 条被误拒（转专业 18.4、休学最长 9.3），
        # 所以默认关闭，只在明确知道问题分布时通过环境变量 RAG_MIN_BM25 打开。
        self.min_bm25 = min_bm25
        self.embedder = load_embedder()

    def ask(self, question: str) -> dict:
        started = time.perf_counter()
        # 多召回一些候选，再做句级重排，避免精确答案因排序靠后而被丢掉
        candidates = self.index.search(
            question,
            top_k=max(self.top_k * 3, 15),
            mode=self.mode,
            embedder=self.embedder,
            rrf_k=self.rrf_k,
        )
        best_bm25 = max((c["bm25"] for c in candidates), default=0.0)
        if candidates and best_bm25 < self.min_bm25:
            return {
                "question": question,
                "answer": (
                    f"根据现有资料无法确定：知识库中没有与该问题直接相关的政策条款"
                    f"（最高相关度 {best_bm25:.1f}，低于拒答阈值 {self.min_bm25:.1f}）。"
                    "可以补充相关文件，或换个更具体的问法。"
                ),
                "contexts": [],
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "used_llm": False,
                "mode": self.mode,
                "top_k": self.top_k,
            }
        hits = rerank_by_sentence(candidates, question, self.top_k, self.index.bm25.idf)
        if not judge_answerable(question, hits, best_bm25):
            return {
                "question": question,
                "answer": GUIDANCE_ANSWER,
                "contexts": [],
                "refused": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "used_llm": False,
                "mode": self.mode,
                "top_k": self.top_k,
            }
        contexts = [
            {
                "id": i + 1,
                "doc_id": h["chunk"].doc_id,
                "title": h["chunk"].title,
                "chunk_index": h["chunk"].index,
                "score": round(h["score"], 4),
                "snippet": best_snippet(h["chunk"].text, question),
                "text": h["chunk"].text,
            }
            for i, h in enumerate(hits)
        ]
        used_llm = llm.is_configured()
        if used_llm:
            try:
                answer = llm.chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_prompt(question, hits)},
                    ]
                )
            except Exception as exc:  # 接口失败时不让整个 demo 崩
                answer = extractive_answer(question, hits) + f"\n\n（生成失败：{exc}）"
                used_llm = False
        else:
            answer = extractive_answer(question, hits)
        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "used_llm": used_llm,
            "mode": self.mode,
            "top_k": self.top_k,
        }

    # ------------------------------------------------------------------
    # 流式接口：先给检索结果（毫秒级），再逐字吐生成内容。
    # 上线测评界面用这个，用户 1 秒内就能看到引用，不用干等整段生成。
    # ------------------------------------------------------------------
    def prepare(self, question: str):
        """检索 + 句级重排，返回 (contexts, hits, 检索耗时ms, 拒答文案或 None)。"""
        started = time.perf_counter()
        candidates = self.index.search(
            question,
            top_k=max(self.top_k * 3, 15),
            mode=self.mode,
            embedder=self.embedder,
            rrf_k=self.rrf_k,
        )
        best_bm25 = max((c["bm25"] for c in candidates), default=0.0)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 1)
        if candidates and best_bm25 < self.min_bm25:
            return (
                [],
                [],
                retrieval_ms,
                "根据现有资料无法确定：知识库里没有和这个问题直接相关的政策条款。"
                "可以换个更具体的问法，或者把相关文件补充进知识库。",
            )
        hits = rerank_by_sentence(candidates, question, self.top_k, self.index.bm25.idf)
        gated = not judge_answerable(question, hits, best_bm25)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 1)
        if gated:
            return [], [], retrieval_ms, GUIDANCE_ANSWER
        contexts = [
            {
                "id": i + 1,
                "doc_id": h["chunk"].doc_id,
                "title": h["chunk"].title,
                "chunk_index": h["chunk"].index,
                "score": round(h["score"], 4),
                "snippet": best_snippet(h["chunk"].text, question),
                "text": h["chunk"].text,
            }
            for i, h in enumerate(hits)
        ]
        return contexts, hits, retrieval_ms, None

    def ask_stream(self, question: str):
        """生成器：{"type":"retrieval"} -> 若干 {"type":"delta"} -> {"type":"done"}。"""
        started = time.perf_counter()
        key = (question.strip(), self.mode, self.top_k)
        contexts, hits, retrieval_ms, refusal = self.prepare(question)
        yield {"type": "retrieval", "contexts": contexts, "retrieval_ms": retrieval_ms}

        if refusal is not None:
            yield {"type": "delta", "text": refusal}
            yield {"type": "done", "result": {
                "question": question,
                "answer": refusal,
                "contexts": [],
                "refused": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "retrieval_ms": retrieval_ms,
                "gen_ms": 0.0,
                "used_llm": False,
                "mode": self.mode,
                "cached": False,
            }}
            return

        if _cache_on() and key in _CACHE:
            cached = _CACHE[key]
            yield {"type": "delta", "text": cached["answer"]}
            result = dict(cached)
            result["retrieval_ms"] = retrieval_ms
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            result["cached"] = True
            yield {"type": "done", "result": result}
            return

        gen_started = time.perf_counter()
        answer = ""
        used_llm = llm.is_configured()
        if used_llm:
            try:
                for piece in llm.stream(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_prompt(question, hits)},
                    ]
                ):
                    answer += piece
                    yield {"type": "delta", "text": piece}
            except Exception as exc:  # 生成失败不让整个页面崩，退回检索摘录
                answer = extractive_answer(question, hits) + f"\n\n（生成失败：{exc}）"
                used_llm = False
                yield {"type": "delta", "text": answer}
        else:
            answer = extractive_answer(question, hits)
            yield {"type": "delta", "text": answer}

        gen_ms = round((time.perf_counter() - gen_started) * 1000, 1)
        result = {
            "question": question,
            "answer": answer.strip(),
            "contexts": contexts,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "retrieval_ms": retrieval_ms,
            "gen_ms": gen_ms,
            "used_llm": used_llm,
            "mode": self.mode,
            "cached": False,
        }
        if _cache_on() and used_llm and result["answer"]:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = {k: v for k, v in result.items() if k not in ("retrieval_ms", "latency_ms")}
        yield {"type": "done", "result": result}

