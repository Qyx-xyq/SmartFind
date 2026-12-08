# -*- coding: utf-8 -*-
"""core 算法层
==============
detector.py  YOLOv8 候选区域检测与裁剪（M4）+ 水杯离线预判表查询
matcher.py   CLIP 图文特征提取与打分（M5）
text_norm.py 中英词典与 Prompt 构造（M5 文本侧）

将项目根目录加入 sys.path，保证内部可 `from config import ...`，
并且无论从哪个入口启动（streamlit run app/main.py、python scripts/xxx.py）
都能找到同级模块。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
