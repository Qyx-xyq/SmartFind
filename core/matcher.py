# -*- coding: utf-8 -*-
"""CLIP 图文语义匹配（M5 图像-文本侧）
=====================================
原为根目录 CLIP.py 的后半部分，现归位到算法层：
  - load_clip_model      模型单例加载
  - CLIPMatcher          基础匹配：文本 vs 候选裁片，余弦相似度排序
  - EnhancedMatcher      增强匹配：多译法扩展 + 背景锚定分差防误报
文本侧的词典与 Prompt 构造在 core/text_norm.py，本文件只负责编码与打分。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


import torch
import clip

from core.text_norm import (
    BACKGROUND_ANCHORS, COLOR_ZH2EN, SUPPORTED_CLASSES,
    expanded_prompts, format_prompt, normalize_query,
)

# 校准后的判定阈值（第3步：0.25→0.29，雨伞误报 37/45→17/45，F1 最优）
THRESHOLD = 0.29
# 开放词汇背景锚定边距：查询分数需比"空场景"锚点高出这么多
MARGIN = 0.04  # 校准值：真目标下限(红书包bk_red_02 boost分差0.043/笔袋0.063)与杂图上限(0.037)之间

# ============================================================================
# 二、CLIP 模型加载与匹配器
# ============================================================================
# ================= 全局模型单例 =================
_GLOBAL_MODEL = None
_GLOBAL_PREPROCESS = None
_GLOBAL_DEVICE = None


def load_clip_model(model_name="ViT-B/32"):
    global _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    if _GLOBAL_MODEL is not None:
        return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    _GLOBAL_DEVICE = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
    print(f"正在加载 CLIP 模型: {model_name} (设备: {_GLOBAL_DEVICE})...")
    _GLOBAL_MODEL, _GLOBAL_PREPROCESS = clip.load(model_name, device=_GLOBAL_DEVICE)
    print("CLIP 模型加载完成！")
    return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE


# ================= 基础匹配器（兼容接口） =================
class CLIPMatcher:
    def __init__(self, model_name="ViT-B/32", threshold=THRESHOLD):
        self.model, self.preprocess, self.device = load_clip_model(model_name)
        self.threshold = threshold

    def _format_text(self, text_query):
        return format_prompt(text_query)

    def match_images(self, text_query: str, candidate_images: list, top_k: int = 5):
        if not str(text_query or "").strip():
            return {"status": "error", "is_found": False, "message": "输入文本为空",
                    "best_score": 0.0, "top_k_results": []}
        if not candidate_images:
            return {"status": "error", "is_found": False, "message": "未收到候选子图",
                    "best_score": 0.0, "top_k_results": []}
        try:
            formatted = format_prompt(text_query)
            with torch.no_grad():
                tok = clip.tokenize([formatted]).to(self.device)
                tf = self.model.encode_text(tok)
                tf /= tf.norm(dim=-1, keepdim=True)
                batch = torch.stack([self.preprocess(im) for im in candidate_images]).to(self.device)
                feats = self.model.encode_image(batch).float()
                feats /= feats.norm(dim=-1, keepdim=True)
                scores = (tf.float() @ feats.T).squeeze(0).cpu().numpy().tolist()
            results = sorted(zip(candidate_images, scores), key=lambda x: -x[1])[:top_k]
            best = results[0][1] if results else 0.0
            return {"status": "success", "is_found": best >= self.threshold,
                    "best_score": round(best, 4), "top_k_results": results,
                    "message": "✅ 找到目标！" if best >= self.threshold
                    else "❌ 未找到目标（相似度未达到阈值）"}
        except Exception as e:
            return {"status": "error", "is_found": False,
                    "message": f"图像编码或匹配失败: {e}",
                    "best_score": 0.0, "top_k_results": []}


# ================= 增强匹配器（项目主力） =================
class EnhancedMatcher:
    """接口与 CLIPMatcher.match_images 兼容。"""

    def __init__(self, clip_model, preprocess, device, threshold=THRESHOLD):
        self.model = clip_model
        self.preprocess = preprocess
        self.device = device
        self.threshold = threshold

    @torch.no_grad()
    def encode_text(self, texts):
        """多 prompt 平均嵌入（同义词×模板融合），统一 float32 防 MPS fp16 崩溃。"""
        feats = [self.model.encode_text(clip.tokenize([t]).to(self.device))
                 for t in texts]
        f = torch.cat(feats).mean(0)
        return (f / f.norm()).float()

    @torch.no_grad()
    def encode_text_multi(self, texts):
        """每条 prompt 单独编码成一行（不做平均），供 max-pooling 使用。"""
        feats = [self.model.encode_text(clip.tokenize([t]).to(self.device))
                 for t in texts]
        m = torch.cat(feats).float()
        return m / m.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_images(self, images, batch_size=64):
        """分批编码（防大图库一次性进 MPS 撑爆内存），返回归一化特征。"""
        feats = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in
                                 images[i:i + batch_size]]).to(self.device)
            f = self.model.encode_image(batch).float()
            f /= f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu())
            del batch
        return torch.cat(feats)

    @torch.no_grad()
    def match_images(self, text_query, candidate_images, top_k=5):
        if not candidate_images:
            return {"status": "error", "is_found": False, "message": "未收到候选子图",
                    "best_score": 0.0, "top_k_results": []}
        prompts = expanded_prompts(text_query)
        tfs = self.encode_text_multi(prompts)
        feats = self.encode_images(candidate_images)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        # max-pooling：每条 prompt×模板单独打分取最大（设计文档原方案）。
        # 对比 mean-pooling：场景模板("on a desk"/"in a room")不再稀释物品信号，
        # 空桌椅蹭分、暗色物品掉分的问题一并解决。
        mat = (tfs.cpu() @ feats.T)
        if mat.dim() == 1:
            mat = mat.unsqueeze(1)
        scores = mat.max(dim=0).values.tolist()

        # 颜色一致性门控（A优化）：
        # - 排序用"只罚不奖" pen = s + min(0, s-c)：对照色证据只压低
        #   "更像对照色"的图，不给暗色场景加分（防黑查询命中数回归）
        # - 命中判定用"颜色证据增强分" boost = s + (s-c)：红书包这类
        #   颜色查询原始分过不了背景锚定边距，用增强分判定是否命中
        _COLOR_OPPOSITE = {"红色": "黑色", "黑色": "红色"}
        zh, en = None, None
        q = normalize_query(text_query)
        for _zh, _en in COLOR_ZH2EN.items():
            if _zh in q:
                zh, en = _zh, _en
                break
        boost = None
        if zh and zh in _COLOR_OPPOSITE:
            opp_en = COLOR_ZH2EN[_COLOR_OPPOSITE[zh]]
            c_prompts = [re.sub(r"\b" + re.escape(en) + r"\b", opp_en, p_, flags=re.I)
                         for p_ in prompts]
            cmat = (self.encode_text_multi(c_prompts).cpu() @ feats.T)
            if cmat.dim() == 1:
                cmat = cmat.unsqueeze(1)
            cscores = cmat.max(dim=0).values.tolist()
            boost = [s_ + (s_ - c_) for s_, c_ in zip(scores, cscores)]
            scores = [s_ + min(0.0, s_ - c_) for s_, c_ in zip(scores, cscores)]

        results = sorted(zip(candidate_images, scores), key=lambda x: -x[1])
        top_results = results[:top_k]
        best = top_results[0][1] if top_results else 0.0

        if text_query in SUPPORTED_CLASSES:
            # 已校准类别：阈值判定（第1-3步评测验证过）
            found = bool(best >= self.threshold)
        else:
            # 开放词汇：分数需同时过阈值且明显高于背景锚点，防"形状巧合"误报
            bg_mat = (self.encode_text_multi(BACKGROUND_ANCHORS).cpu() @ feats.T)
            if bg_mat.dim() == 1:
                bg_mat = bg_mat.unsqueeze(1)
            bg_scores = bg_mat.max(dim=0).values.tolist()
            # 逐裁片自比：每张裁片拿自己的查询分减自己的背景锚分。
            # 旧实现拿"最佳裁片的查询分"比"全场最差裁片的背景分"，
            # 同图里一把椅子就能稀释掉真目标的分差（笔袋误杀根因）。
            if boost is not None:
                found = bool(any(bb_ >= self.threshold and (bb_ - bg_) >= MARGIN
                                 for bb_, bg_ in zip(boost, bg_scores)))
            else:
                found = bool(any(sc_ >= self.threshold and (sc_ - bg_) >= MARGIN
                                 for sc_, bg_ in zip(scores, bg_scores)))
        return {"status": "success", "is_found": found,
                "best_score": round(best, 4), "top_k_results": top_results,
                "prompts": prompts,
                "message": ("✅ 找到目标！" if found
                            else "❌ 未找到目标（未超过背景锚点，图库中可能没有该物品）")}
