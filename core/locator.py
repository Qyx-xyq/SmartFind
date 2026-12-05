# -*- coding: utf-8 -*-
"""兼容转发壳 —— 真正实现已合并到根目录 YOLO.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.locator），
本文件保留下来，仅把符号从 YOLO.py 转发出去。精定位/GD 改动请编辑 YOLO.py。
"""
from YOLO import (  # noqa: F401
    clip_slide_locate, locate_object, gd_detect, get_gd,
    GD_QUERY_MAP, GD_ASPECT_STRICT,
)
