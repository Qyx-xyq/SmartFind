# -*- coding: utf-8 -*-
"""兼容转发壳 —— 真正实现已合并到根目录 YOLO.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.detector），
本文件保留下来，仅把符号从 YOLO.py 转发出去。检测算法改动请编辑 YOLO.py。
"""
from YOLO import (  # noqa: F401
    YOLODetector, ITEM_CLASSES, DISPLAY_ITEM_CLASSES, SCENE_CLASSES, YOLO_KWARGS,
)
