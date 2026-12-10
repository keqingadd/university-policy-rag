"""上线测评界面（对外）：只保留「问 → 答案 → 依据」三件事。

和 app.py 的区别：
  内部调试版 app.py   —— 有索引目录、top_k、检索模式、调试 JSON，给自己调参用
  测评版  app_public.py —— 没有开关、没有 JSON，只呈现产品本身的问答体验：
                          流式答案、逐句引用、依据可展开核对

启动：streamlit run app_public.py --server.port 8502
"""
from __future__ import annotations

import html
import os
import re
import threading
import time
from pathlib import Path

import streamlit as st

from src import llm
from src.index import RagIndex
from src.pipeline import RagPipeline

st.set_page_config(
    page_title="学生政策问答助手",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INDEX_DIR = os.environ.get("RAG_INDEX", "data/index")

CSS = """
<style>
  [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
  [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { visibility: hidden; height: 0; }
  header[data-testid="stHeader"] { display: none; }
  .block-container { max-width: 860px; padding: 1.1rem 1rem 7rem; }
  html, body, [class*='css'] { font-family: 'Inter', 'Microsoft YaHei', 'PingFang SC', system-ui, sans-serif; }

  /* ---------- 顶栏 ---------- */
  .brand { display: flex; align-items: center; gap: 8px; font-size: .95rem; font-weight: 700; color: #0F172A; letter-spacing: .2px; }
  .brand .logo { width: 26px; height: 26px; border-radius: 8px; background: linear-gradient(135deg,#1D4ED8,#3B82F6); color: #fff; display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; }
  .brand .env { font-size: .7rem; font-weight: 500; color: #64748B; background: #F1F5F9; border-radius: 999px; padding: 2px 8px; margin-left: 2px; }

  /* ---------- 首屏 ---------- */
  .hero { margin: 26px 0 6px; }
  .hero h1 { font-size: 2rem; line-height: 1.25; margin: 0 0 10px; color: #0F172A; font-weight: 800; letter-spacing: -.5px; }
  .hero h1 em { font-style: normal; background: linear-gradient(180deg, transparent 62%, #DBEAFE 62%); padding: 0 3px; }
  .hero p { margin: 0; color: #475569; font-size: .96rem; line-height: 1.75; max-width: 640px; }
  .hero .tags { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 16px; }
  .tag { font-size: .74rem; color: #1E40AF; background: #EEF4FF; border: 1px solid #DCE7FF; border-radius: 999px; padding: 3px 10px; }
  .sect { font-size: .78rem; font-weight: 600; color: #64748B; letter-spacing: .6px; margin: 30px 0 10px; }

  /* ---------- 建议问题卡片 ---------- */
  div[data-testid="stButton"] > button {
    width: 100%; text-align: left; white-space: normal; height: auto; min-height: 60px;
    padding: 11px 14px; border-radius: 12px; border: 1px solid #E7EAF0; background: #fff;
    color: #1F2937; font-size: .86rem; line-height: 1.5; box-shadow: 0 1px 2px rgba(16,24,40,.04);
    transition: all .16s ease;
  }
  div[data-testid="stButton"] > button:hover {
    border-color: #93B4F8; color: #1D4ED8; box-shadow: 0 6px 18px rgba(37,99,235,.12); transform: translateY(-1px);
    background: #FCFDFF;
  }
  div[data-testid="stButton"] > button p { font-size: .86rem; }

  /* ---------- 对话 ---------- */
  .turn { margin: 18px 0 4px; }
  .urow { display: flex; justify-content: flex-end; }
  .ububble { background: #1D4ED8; color: #fff; border-radius: 14px 14px 4px 14px; padding: 9px 14px;
             max-width: 78%; font-size: .9rem; line-height: 1.6; box-shadow: 0 2px 6px rgba(29,78,216,.18); }
  .arow { display: flex; gap: 10px; margin-top: 14px; }
  .amark { flex: 0 0 28px; width: 28px; height: 28px; border-radius: 9px; margin-top: 2px;
           background: linear-gradient(135deg,#1D4ED8,#60A5FA); color: #fff; font-size: .75rem;
           display: flex; align-items: center; justify-content: center; }
  .abody { flex: 1; min-width: 0; }
  .atext { color: #1F2937; font-size: .93rem; line-height: 1.85; }
  .atext sup.c { color: #1D4ED8; font-weight: 600; font-size: .68rem; margin: 0 1px; }
  .caret { display: inline-block; width: 2px; height: 1em; background: #1D4ED8; vertical-align: -2px; animation: blink 1s steps(2,start) infinite; }
  @keyframes blink { 50% { opacity: 0; } }
  .ameta { margin-top: 8px; color: #94A3B8; font-size: .74rem; letter-spacing: .2px; }
  .gbox { background: #F8FAFC; border: 1px solid #EEF2F7; border-left: 3px solid #C7D2FE;
          border-radius: 10px; padding: 12px 14px; color: #475569; font-size: .9rem; line-height: 1.95; }
  div[class*="st-key-src_"] { margin-top: 2px; }
  div[class*="st-key-src_"] button {
    min-height: 38px; height: 38px; padding: 0 12px; border-radius: 10px; font-size: .78rem;
    color: #334155; border: 1px solid #EDF0F5; background: #FAFBFD; box-shadow: none;
    justify-content: flex-start; width: 100%;
  }
  div[class*="st-key-src_"] button p { flex: 1 1 auto; width: 100%; font-weight: 600; text-align: left; }
  div[class*="st-key-src_closed_"] button p::after { content: "▾"; float: right; color: #94A3B8; }
  div[class*="st-key-src_open_"] button p::after { content: "▴"; float: right; color: #94A3B8; }
  div[class*="st-key-src_"] button:hover { border-color: #BFD3FB; background: #F5F8FF; color: #1D4ED8; transform: none; }
  div[class*="st-key-src_"] button:focus:not(:active) { border-color: #BFD3FB; color: #1D4ED8; }
  .srcbox { padding: 4px 0 2px; }
  .sc { border-left: 2px solid #BFD3FB; background: #fff; border-radius: 6px; padding: 8px 11px; margin: 6px 0; }
  .sc .h { font-size: .78rem; color: #1E3A8A; font-weight: 600; }
  .sc .p { font-size: .7rem; color: #94A3B8; margin: 1px 0 4px; }
  .sc .x { font-size: .8rem; color: #475569; line-height: 1.6; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }

  .foot { color: #A3ADBB; font-size: .72rem; text-align: center; margin-top: 34px; line-height: 1.8; }

  /* 「新对话」做成轻量次级按钮 */
  div[class*="st-key-reset"] button {
    min-height: 34px; height: 34px; padding: 0 14px; border-radius: 999px; font-size: .78rem;
    color: #475569; border: 1px solid #E7EAF0; background: #fff; box-shadow: none;
  }
  div[class*="st-key-reset"] button:hover { color: #1D4ED8; border-color: #93B4F8; background: #F8FAFF; transform: none; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_pipeline(index_dir: str) -> RagPipeline:
    return RagPipeline(RagIndex.load(index_dir), top_k=5, mode="hybrid")


if not Path(INDEX_DIR).exists():
    st.error("知识库索引缺失，请先运行 python scripts/build_index.py")
    st.stop()

pipe = load_pipeline(INDEX_DIR)


EXAMPLES = [
    "家庭经济困难学生认定多久评一次？",
    "勤工助学每周和每月最多能干多少小时？",
    "国家助学贷款一年能贷多少？",
    "国家励志奖学金的资助标准是多少？",
    "考试作弊会受到什么处分？",
    "国家奖学金每学年评审几次？",
]


_USER_BUSY = threading.Event()


def _warmup() -> None:
    """后台预热：把模型拉进显存，并把 6 张常见问题卡预先算好放进答案缓存。

    预热的每一问都跑完整链路（检索 + 门控 + 生成），结果落进 pipeline 的
    答案缓存；用户在首屏点卡片时直接命中缓存，只需重放文本——实测 3–6 ms，
    不再等一次 14B 生成。

    **只在服务进程里跑一次**：缓存挂在 pipeline（st.cache_resource）上，
    每个浏览器标签页是独立 session，若按 session 触发，每开一个新标签页都会
    重跑 6 次生成、把单卡模型占满一分钟，用户这时问的任何问题都要排在后面，
    体感就是「变慢了」。
    """
    from src import pipeline as _pl

    try:
        llm.chat([{"role": "user", "content": "你好"}], max_tokens=1, timeout=120)
    except Exception:
        pass
    if getattr(_pl, "_CACHE", None):
        return  # 本进程已经算过，直接复用
    for q in EXAMPLES:
        # 真人在提问时让路：预计算是后台任务，不该和用户抢同一张卡
        while _USER_BUSY.is_set():
            time.sleep(0.2)
        try:
            for _ in pipe.ask_stream(q):
                pass
        except Exception:
            continue


if not getattr(pipe, "_warm_started", False):
    pipe._warm_started = True
    threading.Thread(target=_warmup, daemon=True).start()

chunks = getattr(pipe.index, "chunks", [])
n_docs = len({c.doc_id for c in chunks}) if chunks else 0

_CITE = re.compile(r"\[(\d+)\]")


def _pretty_doc(doc_id: str) -> str:
    name = doc_id.rsplit(".md", 1)[0]
    name = re.sub(r"^\d+[-_\s]*", "", name)
    return name or doc_id


def _inline(text: str) -> str:
    s = html.escape(text or "")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = _CITE.sub(r'<sup class="c">\1</sup>', s)
    return s.replace("\n", "<br>")


def _cards(contexts: list[dict]) -> str:
    out = []
    for c in contexts:
        out.append(
            f'<div class="sc"><div class="h">{html.escape(_pretty_doc(c["doc_id"]))}</div>'
            f'<div class="p">第 {c["chunk_index"]} 段</div>'
            f'<div class="x">{html.escape(c["snippet"])}</div></div>'
        )
    return "".join(out)


def _turn_html(turn: dict, answer: str | None = None, streaming: bool = False) -> str:
    text = _inline(turn["answer"] if answer is None else answer)
    if streaming:
        text += '<span class="caret"></span>'
    ctx = turn.get("contexts") or []
    secs = (turn.get("latency_ms") or 0) / 1000.0
    # 常见问题是启动时预计算好的，命中缓存只需重放文本；对外就写「即时」，
    # 不暴露「0.0 秒」这种看着像假数据的计时。
    meta = "即时" if turn.get("cached") else f"{secs:.1f} 秒"
    if ctx:
        meta += f" · 依据 {len(ctx)} 条"
    body = (
        f'<div class="gbox">{text}</div>'
        if turn.get("refused")
        else f'<div class="atext">{text}</div>'
    )
    return (
        f'<div class="turn"><div class="urow"><div class="ububble">{_inline(turn["question"])}</div></div>'
        f'<div class="arow"><div class="amark">✦</div><div class="abody">'
        f'{body}<div class="ameta">{meta}</div>'
        f"</div></div></div>"
    )


st.session_state.setdefault("turns", [])
st.session_state.setdefault("pending", None)

# 顶栏：左品牌 / 右「新对话」
has_turns = bool(st.session_state["turns"])
c1, c2 = st.columns([8, 2], vertical_alignment="center")
with c1:
    st.markdown(
        '<div class="brand"><span class="logo">🎓</span>学生政策问答助手'
        '<span class="env">本地部署</span></div>',
        unsafe_allow_html=True,
    )
with c2:
    if has_turns and st.button("新对话", use_container_width=True, key="reset"):
        st.session_state["turns"] = []
        st.session_state["pending"] = None
        for _k in [k for k in st.session_state.keys() if str(k).startswith("open_")]:
            del st.session_state[_k]
        st.rerun()

question = st.chat_input("输入你的问题，例如：家庭经济困难学生认定多久评一次？")
pending = st.session_state.get("pending")
q = question or pending

# 支持 ?q=问题 直接提问（分享给测评者的直达链接，也方便截图取证）
if not q and not st.session_state["turns"]:
    qp = (st.query_params.get("q") or "").strip()
    if qp:
        st.session_state["pending"] = qp
        st.rerun()

if not st.session_state["turns"] and not q:
    st.markdown(
        f"""<div class="hero">
        <h1>把政策原文，<em>问成一句人话</em></h1>
        <p>覆盖 {n_docs} 份高校学生事务政策文件——困难认定、奖助学金、勤工助学、助学贷款、学籍与纪律。
        回答逐句标注出处，点开即可核对原文。</p>
        <div class="tags"><span class="tag">混合检索 BM25 + 向量</span>
        <span class="tag">逐句引用可回溯</span><span class="tag">本地模型离线运行</span></div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sect">常见问题</div>', unsafe_allow_html=True)
    for row in (EXAMPLES[:3], EXAMPLES[3:]):
        cols = st.columns(3, gap="small")
        for col, ex in zip(cols, row):
            if col.button(ex, use_container_width=True, key="ex_" + ex):
                st.session_state["pending"] = ex
                st.rerun()
else:
    for idx, turn in enumerate(st.session_state["turns"]):
        st.markdown(_turn_html(turn), unsafe_allow_html=True)
        ctx = turn.get("contexts") or []
        if ctx:
            k_open = f"open_{idx}"
            opened = bool(st.session_state.get(k_open))
            if st.button(
                ("收起依据" if opened else f"查看依据（{len(ctx)} 条）"),
                key=("src_open_" if opened else "src_closed_") + str(idx),
                use_container_width=True,
            ):
                st.session_state[k_open] = not opened
                st.rerun()
            if opened:
                st.markdown(f'<div class="srcbox">{_cards(ctx)}</div>', unsafe_allow_html=True)

if q:
    st.session_state["pending"] = None
    _USER_BUSY.set()
    with st.spinner(""):
        slot = st.empty()
        text = ""
        cur = {"question": q, "answer": "", "contexts": [], "latency_ms": 0.0, "cached": False}
        for ev in pipe.ask_stream(q):
            if ev["type"] == "retrieval":
                cur["contexts"] = ev["contexts"]
            elif ev["type"] == "delta":
                text += ev["text"]
                slot.markdown(_turn_html({**cur, "answer": text}, answer=text, streaming=True), unsafe_allow_html=True)
            else:
                r = ev["result"]
                cur.update(
                    answer=r.get("answer", text),
                    contexts=r.get("contexts", cur["contexts"]),
                    latency_ms=r.get("latency_ms", 0.0),
                    refused=bool(r.get("refused")),
                    cached=bool(r.get("cached")),
                )
        _USER_BUSY.clear()
        text = cur["answer"] or text
        slot.markdown(_turn_html(cur, answer=text), unsafe_allow_html=True)
        st.session_state["turns"].append(cur)
        if len(st.session_state["turns"]) > 20:
            st.session_state["turns"] = st.session_state["turns"][-20:]
        st.rerun()

if st.session_state["turns"]:
    st.markdown(
        '<div class="foot">回答依据知识库原文生成 · 标注编号可在「查看依据」中逐条核对<br>'
        f"{n_docs} 份公开政策文件 · 本地模型离线运行</div>",
        unsafe_allow_html=True,
    )
