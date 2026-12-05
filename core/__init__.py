<<<<<<< HEAD
# -*- coding: utf-8 -*-
"""core 算法层：detector（M4 YOLO）+ matcher（M5 CLIP）+ text_norm（M5 文本）。"""
=======
"""
SmartFind 算法层
-----------------
detector.py  YOLO 候选区域检测与裁剪
matcher.py   CLIP 图文特征提取与相似度打分
text_norm.py 中文描述 -> 英文监控场景 prompt

把项目根目录加入 sys.path，保证 core 内部可以 `from config import ...`，
无论从哪个目录启动都能找到配置。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
>>>>>>> origin/main
