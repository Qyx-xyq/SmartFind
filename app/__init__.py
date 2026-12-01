"""
SmartFind 界面层（Streamlit）
------------------------------
main.py                 总入口：登录态判断 + 页面路由
pages/auth.py           登录 / 注册
pages/search.py         智能检索
pages/register_item.py  失物登记
pages/admin.py          管理员后台

把项目根目录加入 sys.path，保证内部可以 `from config import ...` 与 `from core.xxx import ...`。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
