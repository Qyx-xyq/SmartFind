<<<<<<< HEAD
# -*- coding: utf-8 -*-
"""兼容转发壳 —— 真正实现已合并到根目录 CLIP.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.matcher），
本文件保留下来，仅把符号从 CLIP.py 转发出去。算法改动请编辑 CLIP.py。
"""
from CLIP import (  # noqa: F401
    CLIPMatcher, EnhancedMatcher, load_clip_model, THRESHOLD, MARGIN,
)
=======
# ==========================================
# 解决 Mac 系统下 OpenMP 库冲突导致的崩溃
# 必须放在所有 import 的最前面！
# ==========================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

"""
CLIP 图文语义匹配模块 (M5)
负责人：黄涵
说明：
1. 中文词典与翻译逻辑已抽到 core/text_norm.py，本文件只负责特征提取与打分。
2. 采用 Batch Inference 批处理，速度极快。
3. 模型以单例方式加载，进程内只加载一次。
"""

import torch
import clip
from PIL import Image

from core.text_norm import format_text
from config import CLIP_MODEL_NAME, CLIP_THRESHOLD

# ================= 全局模型单例加载 =================
_GLOBAL_MODEL = None
_GLOBAL_PREPROCESS = None
_GLOBAL_DEVICE = None

def load_clip_model(model_name=CLIP_MODEL_NAME):
    global _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    if _GLOBAL_MODEL is not None:
        return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    
    _GLOBAL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在加载 CLIP 模型: {model_name} (设备: {_GLOBAL_DEVICE})...")
    _GLOBAL_MODEL, _GLOBAL_PREPROCESS = clip.load(model_name, device=_GLOBAL_DEVICE)
    print("CLIP 模型加载完成！")
    return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE


# ================= 核心匹配类 =================
class CLIPMatcher:
    def __init__(self, model_name=CLIP_MODEL_NAME, threshold=CLIP_THRESHOLD):
        self.model, self.preprocess, self.device = load_clip_model(model_name)
        self.threshold = threshold

    def match_images(self, text_query: str, candidate_images: list, top_k: int = 5):
        if text_query is None or not str(text_query).strip():
            return {"status": "error", "is_found": False, "message": "输入文本为空", "best_score": 0.0, "top_k_results": []}
        if not candidate_images:
            return {"status": "error", "is_found": False, "message": "未收到候选子图", "best_score": 0.0, "top_k_results": []}

        top_k = min(top_k, len(candidate_images))
        
        # 中文描述 -> 英文 prompt（词典优先，未命中降级在线翻译）
        formatted_text = format_text(text_query)

        try:
            with torch.no_grad():
                # 文本特征提取
                text_input = clip.tokenize([formatted_text]).to(self.device)
                text_features = self.model.encode_text(text_input)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                # 图像特征批量提取
                image_inputs = torch.stack([self.preprocess(img) for img in candidate_images]).to(self.device)
                image_features = self.model.encode_image(image_inputs)
                image_features /= image_features.norm(dim=-1, keepdim=True)

                # 计算相似度（text_features 与 image_features 均已 L2 归一化，点积即余弦）
                scores = (text_features @ image_features.T).squeeze(0).cpu().numpy().tolist()

            # 排序与聚合
            results = list(zip(candidate_images, scores))
            results.sort(key=lambda x: x[1], reverse=True)

            top_results = results[:top_k]
            best_score = top_results[0][1] if top_results else 0.0
            is_found = best_score >= self.threshold

            return {
                "status": "success",
                "is_found": is_found,
                "best_score": round(best_score, 4),
                "top_k_results": top_results,
                "message": "✅ 找到目标！" if is_found else "❌ 未找到目标（相似度未达到阈值）"
            }
            
        except Exception as e:
            return {"status": "error", "is_found": False, "message": f"图像编码或匹配失败: {str(e)}", "best_score": 0.0, "top_k_results": []}
>>>>>>> origin/main
