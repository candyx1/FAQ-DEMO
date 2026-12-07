from dataclasses import dataclass
import os
from uuid import uuid4

import streamlit as st

from faq.config import RESULTS_DIR, ROOT
from faq.feedback import FeedbackStore, adjusted_scores
from faq.search import FAQEngine, SearchResult, Thresholds, clean, read_json


@dataclass
class Turn:
    id: str
    query: str
    trace: SearchResult
    route: str
    before: dict[str, float]
    options: tuple[str, ...]
    chosen: str | None = None
    declined: bool = False
    after: dict[str, float] | None = None


@st.cache_resource(show_spinner="正在载入本地模型…")
def load_engine(device):
    return FAQEngine(device)


def add_turn(query, engine, thresholds, store):
    if not clean(query):
        return False
    trace = engine.search(query)
    route = thresholds.route(trace.candidates)
    if route == "ambiguous":
        before = adjusted_scores(trace.candidates, store.margin(trace.candidates))
        options = tuple(sorted(before, key=before.__getitem__, reverse=True))
    else:
        before = {item.id: item.score for item in trace.candidates[:2]}
        options = tuple(before)
    st.session_state.turns.append(Turn(uuid4().hex, query, trace, route, before, options))
    return True


def render_reply(turn, engine, store, current):
    if turn.route == "out":
        st.write("知识库里没有找到足够匹配的答案。可以换个说法，或联系人工客服。")
    elif turn.declined:
        st.write("请补充你想了解的内容，我再帮你查找。")
    elif turn.route == "clear" or turn.chosen:
        faq = engine.by_id[turn.chosen or turn.options[0]]
        st.caption(f"{faq.category} · {faq.question}")
        st.write(faq.answer)
    elif current:
        st.write("你想问的是哪一个？")
        for faq_id in turn.options:
            if st.button(engine.by_id[faq_id].question, key=f"{turn.id}-{faq_id}", width="stretch"):
                before, after = store.record_choice(turn.id, turn.trace.candidates, faq_id)
                turn.before = adjusted_scores(turn.trace.candidates, before)
                turn.after = adjusted_scores(turn.trace.candidates, after)
                turn.chosen = faq_id
                st.rerun()
        if st.button("都不是", key=f"{turn.id}-none", width="stretch"):
            turn.declined = True
            st.rerun()
    else:
        st.caption("已跳过这一轮澄清。")


def render_trace(turn, engine):
    if turn is None:
        st.caption("提交问题后，这里会显示候选分数和反馈记录。")
        return
    labels = {"clear": "直接回答", "ambiguous": "请用户确认", "out": "请求改写"}
    first, second = turn.trace.candidates[:2]
    status = "用户已确认" if turn.chosen else "等待改写" if turn.declined else labels[turn.route]
    st.markdown(f"**{status}**")
    st.caption(f"召回与重排 {turn.trace.total_ms:.0f} ms · 前两名语义分差 {first.score - second.score:.4f}")
    rows = []
    for faq_id in turn.options:
        before = turn.before[faq_id]
        rows.append({
            "候选问题": engine.by_id[faq_id].question,
            "反馈前": f"{before:.4f}",
            "反馈后": f"{turn.after[faq_id]:.4f}" if turn.after else "—",
        })
    st.table(rows)
    if turn.chosen:
        alternative = next(faq_id for faq_id in turn.options if faq_id != turn.chosen)
        st.success(f"已记录偏好：{engine.by_id[turn.chosen].question} 优先于 {engine.by_id[alternative].question}")
    if turn.declined:
        st.caption("本轮选择了「都不是」，已跳过排序更新。")


def main():
    st.set_page_config(page_title="电商客服 FAQ", page_icon="💬", layout="wide")
    st.title("电商客服 FAQ")
    try:
        metrics = RESULTS_DIR / "metrics.json"
        thresholds = (
            Thresholds(**read_json(metrics)["thresholds"])
            if metrics.exists()
            else Thresholds(reject_below=0.50, clarify_within=0.15, dense_floor=0.70)
        )
        engine = load_engine(os.environ.get("FAQ_DEVICE", "auto"))
    except (OSError, ValueError, KeyError) as error:
        st.error(f"本地服务无法初始化：{error}。请检查 README.md 的运行步骤。")
        st.stop()
    store = FeedbackStore(os.environ.get("FAQ_FEEDBACK_DB", ROOT / "runtime" / "feedback.sqlite3"))
    st.caption(f"本地推理 · {engine.device.upper()} · {len(engine.catalog)} 条模拟店铺问答")
    if "turns" not in st.session_state:
        st.session_state.turns = []
    turns = st.session_state.turns
    conversation, trace = st.columns([1.45, 1], gap="large")
    with conversation:
        st.subheader("客服对话")
        with st.container(height=440, border=True, autoscroll=True):
            if not turns:
                with st.chat_message("assistant"):
                    st.write("你好，可以问我物流、退款、退换货或发票问题。")
            for index, turn in enumerate(turns):
                with st.chat_message("user"):
                    st.text(turn.query)
                with st.chat_message("assistant"):
                    render_reply(turn, engine, store, index == len(turns) - 1)
        query = st.chat_input("输入你的问题", max_chars=180)
        if query and add_turn(query, engine, thresholds, store):
            st.rerun()
    with trace:
        st.subheader("推理与反馈")
        render_trace(turns[-1] if turns else None, engine)


if __name__ == "__main__":
    main()
