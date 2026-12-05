# -*- coding: utf-8 -*-
"""兼容转发壳 —— 真正实现已合并到根目录 CLIP.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.matcher），
本文件保留下来，仅把符号从 CLIP.py 转发出去。算法改动请编辑 CLIP.py。
"""
from CLIP import (  # noqa: F401
    CLIPMatcher, EnhancedMatcher, load_clip_model, THRESHOLD, MARGIN,
)
