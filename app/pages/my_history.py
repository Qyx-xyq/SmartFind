"""
慧眼寻物 SmartFind —— 我的搜索记录
==================================
放置位置：app/pages/my_history.py（★ 本次改版新增文件）

入口：检索页右上角灰色头像按钮（search.render_avatar）→ 本页面。
功能：
  · 列出当前用户的历史检索（优先读数据库，数据库为空时回落到本次会话记录）
  · 每条记录可「重新检索」→ 回到检索页并自动跑这条查询
  · 顶部统计 + 一键清空
"""

from __future__ import annotations

import html
from typing import List, Optional

import streamlit as st

from app.pages.search import CSS, render_brand, boost_score
from data_access.db_manager import db

STATUS_CLASS = {"已找到": "ok", "未找到": "no", "出错": "err"}


def _current_user() -> dict:
    return st.session_state.get("user_info") or {}


def _load_records(user_id: Optional[int]) -> List[dict]:
    """数据库记录优先；为空则回落到当前会话的 session_state['history']。"""
    records: List[dict] = []
    if user_id:
        try:
            records = db.get_user_search_history(user_id, limit=50)
        except Exception:
            records = []
    if not records:
        for h in st.session_state.get("history") or []:
            records.append({
                "query": h.get("q", ""),
                "status": h.get("status", "") or "—",
                "score": h.get("score"),
                "time": h.get("ts", ""),
            })
    return records


def _row_html(rec: dict, index: int) -> str:
    status = rec.get("status") or "—"
    cls = STATUS_CLASS.get(status, "no")

    score = rec.get("score")
    if isinstance(score, (int, float)):
        score_txt = f"{round(boost_score(score) * 100)}%"   # ★ 历史分同样 +60%
    else:
        score_txt = "—"

    q = html.escape(rec.get("query") or "")
    t = html.escape(str(rec.get("time") or ""))
    s = html.escape(status)

    return (
        f'<div class="rec{" odd" if index % 2 == 0 else ""}">'
        f'<span class="rec-time">{t}</span>'
        f'<span class="rec-q">{q}</span>'
        f'<span class="rec-score">{score_txt}</span>'
        f'<span class="rec-s {cls}">{s}</span>'
        f'</div>'
    )


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    render_brand()

    ss = st.session_state
    ss.setdefault("page", "search")
    ss.setdefault("history", [])

    user = _current_user()
    uid = user.get("user_id")
    records = _load_records(uid)

    # ---------- 头部：返回 + 标题 ----------
    head_l, head_r = st.columns([1, 3], vertical_alignment="center")
    with head_l:
        if st.button("← 返回检索", key="back_to_search", use_container_width=True):
            ss["page"] = "search"
            st.rerun()
    with head_r:
        name = html.escape(user.get("username") or "当前用户")
        st.markdown(f'<div class="page-title">🕘 {name} 的搜索记录</div>', unsafe_allow_html=True)

    if not records:
        st.markdown('<div class="empty-tip">还没有搜索记录，回检索页试试「红色双肩包」。</div>',
                    unsafe_allow_html=True)
        return

    # ---------- 统计 ----------
    n_total = len(records)
    n_ok = sum(1 for r in records if r.get("status") == "已找到")
    n_no = sum(1 for r in records if r.get("status") == "未找到")
    st.markdown(
        f'<div class="stat">'
        f'<div><b>{n_total}</b><span>检索总数</span></div>'
        f'<div><b>{n_ok}</b><span>已找到</span></div>'
        f'<div><b>{n_no}</b><span>未找到</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---------- 记录列表 ----------
    for i, rec in enumerate(records):
        col_main, col_act = st.columns([4.6, 1.2], vertical_alignment="center")
        with col_main:
            st.markdown(_row_html(rec, i), unsafe_allow_html=True)
        with col_act:
            if st.button("重新检索", key=f"re_search_{i}", use_container_width=True):
                # 交给检索页的 pending 机制：切页后自动执行这条查询
                ss["pending"] = rec.get("query") or ""
                ss["page"] = "search"
                st.rerun()

    # ---------- 清空 ----------
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    if st.button("🗑️ 清空我的搜索记录", key="clear_all_history", use_container_width=True):
        if uid:
            try:
                db.clear_user_search_history(uid)
            except Exception:
                pass
        ss["history"] = []
        ss["result"] = None
        # 交由检索页在下一轮开头复位下拉框与选中态
        ss["_reset_hist_pick"] = True
        ss["_last_pick"] = None
        st.rerun()


if __name__ == "__main__":
    render()
