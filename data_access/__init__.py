"""
SmartFind 数据访问层
---------------------
db_manager.py  SQLite 读写封装（用户、失物登记）

把项目根目录加入 sys.path，保证内部可以 `from config import DB_PATH`。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
