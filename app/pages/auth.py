# -*- coding: utf-8 -*-
import base64
import io

import streamlit as st
from PIL import Image, ImageChops

from config import ADMIN_INVITE_CODE, LOGO_PATH
from data_access.db_manager import db


def _logo_data_uri(path_str: str, max_w: int = 620):
    """读取 LOGO，裁掉四周白边后转成 data URI，供 <img> 内嵌显示。"""
    try:
        im = Image.open(path_str).convert("RGB")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        diff = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 12 else 0)
        box = diff.getbbox()
        if box:
            im = im.crop(box)
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def show_auth_page():
    # ==========================================
    # 1. 自定义 CSS
    # ==========================================
    st.markdown("""
        <style>
        /* 整体背景渐变 */
        .stApp {
            background: linear-gradient(135deg, #e0f2fe 0%, #f4faff 100%);
        }

        /* 隐藏自带的头部和脚部 */
        header {visibility: hidden;}
        footer {visibility: hidden;}

        /* ★ 主容器适度加宽，减少左右大留白，让输入栏更长 */
        [data-testid="stMainBlockContainer"], .block-container {
            max-width: 780px !important;
            padding-left: 1.2rem !important;
            padding-right: 1.2rem !important;
        }

        /* ★ LOGO 外层白色圆角外框（效果参考 P2） */
        .login-logo-wrap {
            display: flex; justify-content: center; align-items: center;
            margin: 22px auto 6px;
        }
        .login-logo {
            display: inline-flex; align-items: center; justify-content: center;
            background: #ffffff;
            padding: 16px 24px;
            border-radius: 22px;
            border: 1px solid #e8eef7;
            box-shadow: 0 16px 36px rgba(31, 86, 153, 0.14), 0 2px 6px rgba(31, 86, 153, 0.06);
        }
        .login-logo img {
            width: 300px; max-width: 100%; display: block; border-radius: 10px;
        }
        .login-logo .txt {
            font-size: 28px; font-weight: 800; color: #1d4ed8; letter-spacing: 1px;
        }

        .login-subtitle {
            font-size: 14px; color: #64748b;
            margin: 16px 0 26px; text-align: center;
        }

        /* 美化输入框 */
        .stTextInput > div > div > input {
            border-radius: 12px !important;
            border: 1.5px solid #cbd5e1 !important;
            padding: 12px 16px !important;
            font-size: 15px !important;
            background: #ffffff !important;
            transition: all 0.3s ease !important;
        }
        .stTextInput > div > div > input:focus {
            border-color: #3b82f6 !important;
            box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.15) !important;
        }

        /* 美化按钮 */
        .stButton > button, [data-testid="stFormSubmitButton"] > button {
            width: 100% !important;
            border-radius: 12px !important;
            background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
            color: white !important;
            font-weight: 600 !important;
            padding: 12px 0 !important;
            border: none !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease !important;
            margin-top: 10px;
        }
        .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 10px 20px rgba(37, 99, 235, 0.3) !important;
        }

        /* 隐藏表单外部的边框 */
        [data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # ==========================================
    # 2. 页面结构：LOGO + 选项卡
    #    ★ 中间列由 [1, 2.5, 1] 加宽为 [1, 5, 1]，输入栏更长
    # ==========================================
    col1, col2, col3 = st.columns([1, 5, 1])

    with col2:
        logo_uri = _logo_data_uri(str(LOGO_PATH))
        if logo_uri:
            st.markdown(
                f'<div class="login-logo-wrap"><div class="login-logo">'
                f'<img src="{logo_uri}" alt="慧眼寻物 SmartFind"></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="login-logo-wrap"><div class="login-logo">'
                '<span class="txt">慧眼寻物 SmartFind</span></div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="login-subtitle">基于 YOLO 与 CLIP 的智能失物招领系统</div>',
                    unsafe_allow_html=True)

        # 选项卡
        tab1, tab2 = st.tabs(["🔐 账号登录", "✨ 新用户注册"])

        with tab1:
            with st.form("login_form"):
                account = st.text_input("账号", placeholder="请输入用户名 / 手机号 / 学号")
                password = st.text_input("密码", type="password", placeholder="请输入密码")
                submit_login = st.form_submit_button("立即登录")

                if submit_login:
                    success, info = db.login(account, password)
                    if success:
                        st.session_state['logged_in'] = True
                        st.session_state['user_info'] = info
                        st.success("登录成功！正在为您跳转...")
                        st.rerun()
                    else:
                        st.error(f"❌ {info}")

        with tab2:
            with st.form("register_form"):
                new_user = st.text_input("用户名", placeholder="设置您的登录昵称")
                new_phone = st.text_input("手机号", placeholder="请输入 11 位手机号")
                new_sid = st.text_input("学号", placeholder="请输入 8-12 位学号")
                new_pw = st.text_input("密码", type="password", placeholder="设置登录密码")

                # ================= 内部邀请码 =================
                admin_code = st.text_input("管理员内部邀请码", type="password", placeholder="普通用户请留空")
                # ============================================

                submit_reg = st.form_submit_button("注册账号")

                if submit_reg:
                    role_to_assign = "admin" if admin_code == ADMIN_INVITE_CODE else "user"
                    success, msg = db.register(new_user, new_phone, new_sid, new_pw, role=role_to_assign)
                    if success:
                        if role_to_assign == "admin":
                            st.success("🎉 管理员账号注册成功！请切换到登录选项卡。")
                        else:
                            st.success("✅ 注册成功！请切换到登录选项卡。")
                    else:
                        st.error(f"❌ {msg}")


# 如果单独测试这个文件，可以取消下面这两行的注释
# if __name__ == "__main__":
#     st.set_page_config(page_title="登录", layout="wide")
#     show_auth_page()
