"""
慧眼寻物 SmartFind —— 总入口
=============================
职责：判断登录态 -> 渲染登录页 or 主界面；管理员额外显示「管理员后台」标签页。
页面实现全部在 app/pages/ 下，本文件只做路由，不含业务逻辑。

启动方式（在项目根目录）：
    streamlit run app/main.py
"""
import sys
from pathlib import Path

# 脚本被直接执行时（python app/main.py 或 streamlit run app/main.py），
# sys.path[0] 是 app/ 目录而不是项目根，app/__init__.py 不会执行，
# 因此这里必须自己把项目根加进 sys.path，否则 from app.pages... 会 ModuleNotFoundError。
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.pages.auth import show_auth_page
from app.pages import search as search_page
from app.pages import admin as admin_page

st.set_page_config(page_title="慧眼寻物 SmartFind", page_icon="🔍", layout="centered")

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False

if not st.session_state['logged_in']:
    show_auth_page()
else:
    user = st.session_state.get('user_info') or {}
    username = user.get('username', '未知用户')
    role = user.get('role', 'user')

    # 侧边栏
    st.sidebar.success(f"👤 欢迎, {username}")
    st.sidebar.info(f"身份：{'👑 管理员' if role == 'admin' else '👤 普通用户'}")
    if st.sidebar.button("🚪 退出登录", use_container_width=True):
        st.session_state['logged_in'] = False
        st.session_state['user_info'] = None
        st.rerun()

    # ================= 用 Tabs 切换页面 =================
    if role == 'admin':
        # 管理员显示两个标签页
        tab_search, tab_admin = st.tabs(["🔍 智能检索", "⚙️ 管理员后台"])

        with tab_search:
            search_page.main()

        with tab_admin:
            # 直接调用 render()，不再「读文件 + exec」动态执行
            try:
                admin_page.render()
            except Exception as e:
                st.error(f"加载管理后台失败: {e}")
    else:
        # 普通用户只有检索
        search_page.main()
