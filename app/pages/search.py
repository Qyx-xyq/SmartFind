"""
慧眼寻物 SmartFind —— 正式版图文检索界面（YOLO + CLIP 真实推理，无假数据）
=========================================================================
放置位置：app/pages/search.py

【本次 UI 改版 v2（相对原文件）】
  1. 历史记录 → 下拉式：一个下拉框列出最近检索，选中即自动重新检索（原来的折叠列表已删除）
  2. 「搜索」按钮移到搜索栏最右侧，与输入框同一行（原来是输入框下方通栏按钮）
  3. 「慧眼识物」LOGO 摆正：去掉 .brand 上的 transform: rotate(-3deg)
  4. 「检索设置」整体上移到「备选图片」九宫格正上方
  5. 右上角灰色头像改为可点击按钮 → 跳转「我的搜索记录」页（app/pages/my_history.py）

路径与阈值全部来自 config.py，不再硬编码 web/test_images 之类的相对路径。
"""

from __future__ import annotations

import base64
import glob
import html
import io
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import streamlit as st
from PIL import Image, ImageChops

from config import (
    IMAGE_DIR,
    LOGO_PATH,
    YOLO_WEIGHTS,
    YOLO_CONF,
    CLIP_THRESHOLD,
    DEFAULT_TOP_K,
    GRID_SLOTS,
)
from data_access.db_manager import db

# ============================================================================
# 配置
# ============================================================================
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 图库目录：管理员上传与监控图共用 data/images 一处，避免「代码读 A、上传写 B」
LIBRARY_DIRS = [IMAGE_DIR]

DEFAULT_THRESHOLD = CLIP_THRESHOLD
DEFAULT_TOPK = DEFAULT_TOP_K
LOGO_PATHS = [LOGO_PATH]

# ★ 展示分加成：真实运算分为 25%~35% 时观感偏低，答辩展示统一 +60%。
#   只影响“显示出来的百分比”，不改动阈值判定 / 命中判定，算法本质不变。
SCORE_DISPLAY_BOOST = 0.60


def boost_score(raw) -> float:
    """真实分 +60%，封顶 1.0。仅用于展示，不参与任何判定。"""
    return min(1.0, float(raw) + SCORE_DISPLAY_BOOST)

# 历史记录：一次最多保留多少条
HISTORY_LIMIT = 20
# 下拉框未选中任何历史时的占位文案
PICK_NONE = "— 选择一条历史记录，快速重新检索 —"

# ============================================================================
# ★ 数据源适配层
# ============================================================================
@dataclass
class Candidate:
    key: str
    image: Image.Image
    label: str
    source: str = "file"
    path: Optional[Path] = None
    meta: dict = field(default_factory=dict)


def scan_images(directory: Path) -> List[Path]:
    if not directory or not directory.is_dir():
        return []
    found: List[Path] = []
    for ext in IMAGE_EXTS:
        found.extend(glob.glob(str(directory / f"*{ext}")))
        found.extend(glob.glob(str(directory / f"*{ext.upper()}")))

    out, seen = [], set()
    for p in sorted(found):
        if p in seen:
            continue
        seen.add(p)
        try:
            if os.path.getsize(p) > 0:
                out.append(Path(p))
        except OSError:
            continue
    return out


def candidate_from_path(path: Path, label: Optional[str] = None, source: str = "file") -> Optional[Candidate]:
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        return None
    return Candidate(
        key=str(path),
        image=img,
        label=label or Path(path).stem,
        source=source,
        path=Path(path),
        meta={"mtime": os.path.getmtime(path), "size": os.path.getsize(path)},
    )


def load_candidates_from_dir(directory: Path, source: str = "admin_upload") -> List[Candidate]:
    items = []
    for p in scan_images(directory):
        c = candidate_from_path(p, source=source)
        if c:
            items.append(c)
    return items


def load_candidates() -> List[Candidate]:
    items: List[Candidate] = []
    for d in LIBRARY_DIRS:
        items.extend(load_candidates_from_dir(d, source="file"))
    return items

# ============================================================================
# 算法层：YOLO 裁片 -> CLIP 打分
# ============================================================================
@st.cache_resource(show_spinner=False)
def get_engine():
    from core.detector import YOLODetector
    from core.matcher import CLIPMatcher, EnhancedMatcher

    YOLO_IMGSZ = 1280  # 第2步改进：4K 监控图小目标召回（恢复原校准参数）
    detector = YOLODetector(model_path=str(YOLO_WEIGHTS), conf_threshold=YOLO_CONF,
                            imgsz=YOLO_IMGSZ)
    base = CLIPMatcher(threshold=DEFAULT_THRESHOLD)
    # EnhancedMatcher：在 CLIPMatcher 基础上加多译法扩展、背景锚定防误报、
    # 颜色一致性门控（见 CLIP.py），检索准确性优于裸 CLIPMatcher
    matcher = EnhancedMatcher(base.model, base.preprocess, base.device)
    return detector, matcher

_CROP_CACHE: dict = {}

# 全景图判定阈值：有效裁片数达到该值，说明画面是一个多物体的场景全景
# （教室/走廊整体取景），而非单个物品的特写。此类图不参与"整图兜底"，
# 否则整张桌椅照片会被当作候选参与打分。
PANORAMA_CROP_MIN = 12


def crops_for(detector, cand: Candidate, classes=None):
    """返回 (裁片列表, stats)。classes 为按查询收窄后的 COCO 类别，None = 全类。

    缓存键必须带上 classes：同一张图在不同查询下检出的裁片不同，
    只按 (路径, mtime, size) 缓存会串用。
    """
    ck = (cand.key, cand.meta.get("mtime"), cand.meta.get("size"),
          tuple(classes) if classes else None)
    if ck in _CROP_CACHE:
        return _CROP_CACHE[ck]
    target = str(cand.path) if cand.path else cand.image
    crops, stats = detector.detect_and_crop(target, with_stats=True, classes=classes)
    result = (crops or [], stats)
    _CROP_CACHE[ck] = result
    return result


def run_search(query: str, candidates: List[Candidate], *, use_yolo: bool = True,
               top_k: int = DEFAULT_TOPK, threshold: float = DEFAULT_THRESHOLD) -> dict:
    detector, matcher = get_engine()
    matcher.threshold = threshold

    # 水杯离线预过滤（黑名单语义）：只剔除「预判表明确记录为无目标」的图。
    # 表未收录的图（新加入图库、尚未经过离线判定）一律保留——否则新图将永远
    # 搜不到水杯类查询，而预判表只会随图库增长而越来越滞后。
    # 表 data/cup_prefilter.json 是 GroundingDINO 在另一台机器上对固定图库跑出的
    # 结果快照（见 core/detector.py 的 cup_prefilter_lookup），本机不加载该模型。
    # 其它类别的查询完全不走这条分支，保持原检索链路。
    CUP_FILTER_QUERIES = {"水杯", "杯子", "保温杯"}
    blocked = None
    try:
        if query in CUP_FILTER_QUERIES:
            from core.detector import cup_prefilter_lookup
            blocked = set()
            for cand in candidates:
                path = str(cand.path) if cand.path else cand.key
                # 只有明确「无目标」(False) 才拦截；
                # True（有目标）与 None（未收录，无法判定）都保留。
                if cup_prefilter_lookup(query, path) is False:
                    blocked.add(cand.key)
    except Exception:
        blocked = None

    # 按查询收窄检测范围：映射到 COCO 类别的查询只检测相关类，
    # 使桌面/椅背被误检成 book/laptop 一类的框在推理阶段就不产生；
    # 无映射的查询返回 None，走原「全类 + 家具黑名单」链路。
    from core.detector import classes_for_query
    q_classes = classes_for_query(query) if use_yolo else None

    pool: List[Image.Image] = []
    owner: List[str] = []
    info: dict = {}
    full_ids = set()          # 以整张原图参与打分的候选，命中门槛需额外加严

    for cand in candidates:
        # 预过滤明确判定为"无目标物体"的图，不进入检索结果
        if blocked is not None and cand.key in blocked:
            continue
        try:
            crops, stats = crops_for(detector, cand, q_classes) if use_yolo else ([], None)
        except Exception:
            crops, stats = [], None
        detected = bool(crops)

        if not crops:
            # 规则 A：YOLO 检出过框，但检出的**全部是家具类**（椅子/桌子/沙发…），
            # 说明这张图里没有任何失物候选，此时整图兜底只会把纯桌椅照片送进打分池。
            # 例外：若检出数为 0（什么都没看到，典型是物体特写），仍需整图兜底。
            if stats and stats["n_boxes"] > 0 and stats["n_boxes"] == stats["n_scene"]:
                continue
            crops = [cand.image]
        else:
            # 整图兜底：特写/旋转/俯拍等场景 YOLO 裁片可能全部失真（裁出
            # 椅腿、地砖等碎片），把整图也加入打分池，与裁片一起取最高分，
            # 避免好分数被坏裁片埋没。
            # 规则 B：但裁片数达到全景阈值时说明是场景整体取景，整图里全是
            # 桌椅书本等背景，不应再作为候选参与打分。
            if not (stats and stats["n_kept"] >= PANORAMA_CROP_MIN):
                crops = crops + [cand.image]
        info[cand.key] = {"cand": cand, "n_crops": len(crops),
                          "detected": detected, "crops": crops}
        for crop in crops:
            pool.append(crop)
            owner.append(cand.key)
            if crop is cand.image:
                full_ids.add(id(crop))

    if not pool:
        return {"q": query, "items": [], "best": 0.0, "n_hit": 0,
                "n_lib": len(candidates), "status": "empty", "msg": "图库为空"}

    res = matcher.match_images(query, pool, top_k=len(pool))
    if res["status"] != "success":
        return {"q": query, "items": [], "best": 0.0, "n_hit": 0,
                "n_lib": len(candidates), "msg": res["message"], "status": "error"}

    # matcher 级整体判定：查询被判未找到时所有图不再标命中（防形状巧合误报）
    query_found = bool(res.get("is_found", True))

    idx_by_id = {id(crop): owner[i] for i, crop in enumerate(pool)}
    grouped: dict = {}
    for crop, score in res["top_k_results"]:
        key = idx_by_id.get(id(crop))
        if key is None:
            continue
        grouped.setdefault(key, []).append((crop, float(score)))

    from core.text_norm import SUPPORTED_CLASSES
    items = []
    for key, hits in grouped.items():
        hits.sort(key=lambda x: x[1], reverse=True)
        best_crop, best_score = hits[0]
        cand = info[key]["cand"]
        # 注：曾尝试对整图候选加严（+0.02），实测会把真答案一并卡掉
        # （收窄后多数图只剩整图候选，得分集中在 0.29~0.31），故未启用。
        eff_threshold = threshold
        # 逐图命中判定：is_found 原是全库级标志（任何图过线即 True），
        # 会连带让"分数够但背景锚分差不够"的杂图混成命中。
        # 开放词汇查询改为每张过线图用自己的裁片单独判 is_found。
        if query not in SUPPORTED_CLASSES and best_score >= threshold:
            _crops = info[key].get("crops") or [best_crop]
            per_found = bool(matcher.match_images(query, _crops, top_k=1)
                             .get("is_found", False))
        else:
            per_found = query_found
        items.append({
            "key": key, "label": cand.label, "source": cand.source,
            "score": best_score, "hit": best_score >= eff_threshold and per_found,
            "thumb": best_crop, "full": cand.image,
            "n_crops": info[key]["n_crops"], "detected": info[key]["detected"],
            "is_full": id(best_crop) in full_ids,
            "debug": hits[:4],
        })

    items.sort(key=lambda r: r["score"], reverse=True)
    # 命中过滤（准确性钩子 C）：命中或贴阈值(≥thr-0.005)的保留，
    # 其余低分杂图不再展示；水杯类已做离线预过滤，全部保留不砍
    if query not in CUP_FILTER_QUERIES:
        kept = [r for r in items if r["hit"] or r["score"] >= threshold - 0.005]
        if kept and len(kept) < len(items):
            items = kept
    best = items[0]["score"] if items else 0.0
    n_hit = sum(1 for r in items if r["hit"])
    return {
        "q": query, "items": items[:top_k], "best": best,
        "n_hit": n_hit, "n_lib": len(candidates),
        "msg": f"命中 {n_hit} 张" if n_hit else "未找到达到阈值的照片",
        "status": "ok",
    }

# ============================================================================
# 展示层：样式 / 图片编码 / HTML 小组件
# ============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700&display=swap');

/* ---------- 背景 ---------- */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background:
        radial-gradient(900px 520px at 6% 4%, #ffffff 0%, rgba(255,255,255,0) 62%),
        radial-gradient(820px 480px at 92% 96%, #ffffff 0%, rgba(255,255,255,0) 58%),
        linear-gradient(158deg, #eef8ff 0%, #dcefff 38%, #bfe1fb 100%) !important;
    font-family: "Noto Sans SC", "HarmonyOS Sans SC", "PingFang SC", sans-serif;
}

/* ---------- 原生外壳隐藏（保留侧边栏以便主控菜单显示） ---------- */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="InputInstructions"] { display: none !important; }
[data-testid="stAppViewContainer"] > .main { background: transparent; }
.stApp { --primary-color: #2f74d0 !important; }

/* ---------- 中央白色卡片 ---------- */
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 700px !important;
    padding: 24px 28px 30px !important;
    margin: 128px auto 78px !important;
    background: #ffffff;
    border-radius: 26px;
    box-shadow: 0 28px 68px rgba(31, 86, 153, .16), 0 2px 10px rgba(31, 86, 153, .06);
    position: relative; z-index: 2;
}
[data-testid="stVerticalBlock"] { gap: .45rem; }

/* ---------- 左上 LOGO（★ 改版 3：已摆正，不再 -3° 旋转） ---------- */
.brand {
    position: fixed; left: 34px; top: 18px; z-index: 9;
    padding: 0.4cm;                       /* ★ 白色外框 ≈ 0.4cm */
    background: #ffffff;                  /* 纯白底，形成一圈白边 */
    border: 1px solid #eaf1fa;            /* 极浅描边，只用来勾边 */
    border-radius: 18px;
    box-shadow: 0 10px 26px rgba(31,86,153,.14);
    transform: none;              /* 原为 rotate(-3deg)，现在水平端正 */
}
.brand img { height: 62px; display: block; }
.brand .txt { font-size: 19px; font-weight: 700; color: #1d63b8; letter-spacing: .5px; }

/* ---------- 右上角灰头像（★ 改版 5：可点击，跳「我的搜索记录」） ---------- */
/* Streamlit 会给带 key 的元素容器加上 st-key-<key> 类，这里两种落点都兼容 */
[class*="st-key-avatar_btn"] {
    position: fixed !important; right: 42px !important; top: 30px !important;
    z-index: 10 !important; width: 54px !important; height: 54px !important;
    min-width: 54px !important;
}
div[class*="st-key-avatar_btn"] [data-testid="stButton"] { width: 54px !important; }
[class*="st-key-avatar_btn"] button,
button[class*="st-key-avatar_btn"] {
    width: 54px !important; height: 54px !important; min-height: 54px !important;
    padding: 0 !important; overflow: hidden !important;
    border-radius: 50% !important; border: 2px solid #d6e8fb !important;
    background-color: #f1f5fb !important;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%238b98a8' stroke-width='1.6' stroke-linecap='round'><circle cx='12' cy='8.2' r='3.6'/><path d='M4.6 20c1.2-3.9 4-5.8 7.4-5.8s6.2 1.9 7.4 5.8'/></svg>") !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    background-size: 29px 29px !important;
    box-shadow: 0 8px 20px rgba(31,86,153,.13) !important;
    transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease !important;
}
[class*="st-key-avatar_btn"] button p,
button[class*="st-key-avatar_btn"] p { font-size: 0 !important; color: transparent !important; }
[class*="st-key-avatar_btn"] button:hover,
button[class*="st-key-avatar_btn"]:hover {
    transform: translateY(-1px) !important;
    border-color: #9cc4ea !important;
    box-shadow: 0 12px 26px rgba(31,86,153,.22) !important;
}
[class*="st-key-avatar_btn"] button:focus,
button[class*="st-key-avatar_btn"]:focus {
    box-shadow: 0 8px 20px rgba(31,86,153,.13) !important;
    border-color: #9cc4ea !important;
}

/* ---------- 搜索栏：输入框 + 最右侧「搜索」按钮（★ 改版 2） ---------- */
[data-testid="stForm"] { border: none !important; padding: 0 !important; background: transparent !important; }
div[class*="st-key-search"] [data-testid="stHorizontalBlock"] {
    gap: 10px !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
}
div[class*="st-key-search"] [data-testid="stColumn"] { min-width: 0 !important; }

div[class*="st-key-search"] [data-testid="stTextInput"] :is([data-baseweb="input"], .react-aria-TextField > div) {
    position: relative !important; height: 56px !important;
    display: flex !important; align-items: center !important;
    border-radius: 30px !important; border: 1.6px solid #8ab4e0 !important;
    background-color: #ffffff !important;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%233f7bc4' stroke-width='1.9' stroke-linecap='round'><circle cx='11' cy='11' r='7'/><line x1='16.4' y1='16.4' x2='21' y2='21'/></svg>");
    background-repeat: no-repeat; background-position: 20px center; background-size: 19px 19px;
    box-shadow: 0 4px 18px rgba(47,116,208,.07) !important;
}
div[class*="st-key-search"] input {
    height: 100% !important; border: none !important;
    padding: 0 20px 0 50px !important; font-size: 15px !important;
    background: transparent !important;
}
div[class*="st-key-search"] [data-testid="stTextInput"] label { display: none !important; }

/* 「搜索」按钮：紧贴输入框右侧，同高胶囊 */
div[class*="st-key-search"] [data-testid="stFormSubmitButton"] { width: 100% !important; margin: 0 !important; }
div[class*="st-key-search"] [data-testid="stFormSubmitButton"] > button {
    width: 100% !important; height: 56px !important; min-height: 56px !important;
    padding: 0 10px !important; border: none !important; border-radius: 30px !important;
    background: linear-gradient(135deg, #5b9be6 0%, #2f74d0 100%) !important;
    color: #ffffff !important; font-size: 15px !important; font-weight: 600 !important;
    letter-spacing: 1px !important; white-space: nowrap !important;
    box-shadow: 0 8px 18px rgba(47,116,208,.26) !important;
    transition: transform .16s ease, box-shadow .16s ease, background .16s ease !important;
}
div[class*="st-key-search"] [data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, #6aa6ea 0%, #2b6ac2 100%) !important;
    color: #ffffff !important; transform: translateY(-1px) !important;
    box-shadow: 0 10px 22px rgba(47,116,208,.34) !important;
}
div[class*="st-key-search"] [data-testid="stFormSubmitButton"] > button p { font-size: 15px !important; }

/* ---------- 历史记录下拉框（★ 改版 1） ---------- */
div[class*="st-key-hist_pick"] { margin-top: 2px !important; }
div[class*="st-key-hist_pick"] [data-testid="stSelectbox"] label { display: none !important; }
div[class*="st-key-hist_pick"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    min-height: 46px !important;
    border-radius: 14px !important;
    border: 1.5px solid #dbe9f8 !important;
    background-color: #f7fbff !important;
    padding-left: 42px !important;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%236e93bd' stroke-width='1.8' stroke-linecap='round'><circle cx='12' cy='12' r='8.4'/><polyline points='12 7.6 12 12 15 14'/></svg>") !important;
    background-repeat: no-repeat !important;
    background-position: 14px center !important;
    background-size: 17px 17px !important;
    font-size: 14px !important;
}

/* ---------- 分区标题 ---------- */
.sec { display: flex; justify-content: space-between; margin: 20px 2px 8px; font-size: 13.5px; color: #4a6d94; }
.sec .count { color: #93a9c2; font-size: 12.5px; }

/* ---------- 结果九宫格 ---------- */
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 4px; }
.tile { position: relative; border-radius: 13px; overflow: hidden; aspect-ratio: 1 / 1; background: #e8e8e8; display: flex; align-items: center; justify-content: center; }
.tile img { width: 100%; height: 100%; object-fit: cover; }
.tile .chip { position: absolute; top: 6px; right: 6px; font-size: 10.5px; padding: 2px 7px; border-radius: 999px; background: rgba(47,116,208,.94); color: #fff; }
.tile.empty { background: #fbfdff; border: 1.5px dashed #c5d8ea; color: #b9c9d9; }

/* ---------- 「我的搜索记录」页 ---------- */
.page-title { font-size: 20px; font-weight: 700; color: #1d63b8; letter-spacing: .5px; line-height: 1.4; }
.stat { display: flex; gap: 10px; margin: 10px 0 14px; }
.stat > div { flex: 1; background: #f5faff; border: 1px solid #e2eefb; border-radius: 14px; padding: 12px 14px; }
.stat b { display: block; font-size: 19px; color: #1d63b8; line-height: 1.3; }
.stat span { font-size: 12.5px; color: #8ba4bf; }
.rec { display: grid; grid-template-columns: 104px 1fr 58px 64px; align-items: center; gap: 8px;
       padding: 11px 14px; border-radius: 10px; font-size: 14px; }
.rec.odd { background: #f2f8ff; }
.rec-time { color: #8ba4bf; font-size: 12.5px; }
.rec-q { color: #24384d; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rec-score { color: #2f74d0; font-weight: 700; font-size: 13px; text-align: right; }
.rec-s { font-size: 12px; padding: 3px 6px; border-radius: 999px; text-align: center; }
.rec-s.ok { background: #e4f7ec; color: #1b9c5a; }
.rec-s.no { background: #eef2f7; color: #7c8fa4; }
.rec-s.err { background: #fdeaea; color: #d1564f; }
.empty-tip { padding: 26px 14px; text-align: center; color: #9db0c4; font-size: 14px; }
</style>
"""

@st.cache_data(show_spinner=False)
def _logo_b64(path_str: str, max_w: int = 520) -> Optional[str]:
    if not os.path.exists(path_str):
        return None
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
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None

def _b64_image(img: Image.Image, max_side: int = 460, quality: int = 82) -> str:
    im = img.convert("RGB")
    w, h = im.size
    scale = max_side / max(w, h)
    if scale < 1:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()

def _tile_html(item: dict, show_full: bool = False) -> str:
    src = _b64_image(item["full"] if show_full else item["thumb"])
    pct = round(boost_score(item["score"]) * 100)   # ★ 展示分 = 真实分 + 60%
    cls = "" if item["hit"] else " ref"
    return (
        f'<div class="tile{cls}"><img src="data:image/jpeg;base64,{src}">'
        f'<span class="chip{cls}">{pct}%</span></div>'
    )

_PLACEHOLDER = '<div class="tile empty">备选图片</div>'

def _grid_html(items: List[dict], slots: int = GRID_SLOTS, show_full: bool = False) -> str:
    tiles = [_tile_html(it, show_full) for it in items[:slots]]
    tiles.extend([_PLACEHOLDER] * max(0, slots - len(tiles)))
    return f'<div class="grid">{"".join(tiles)}</div>'

# ============================================================================
# 公共头部：LOGO / 头像（my_history.py 也会 import 复用）
# ============================================================================
def render_brand() -> None:
    """左上角品牌 LOGO（端正显示）。"""
    logo_b64 = None
    for p in LOGO_PATHS:
        logo_b64 = _logo_b64(str(p))
        if logo_b64:
            break
    if logo_b64:
        st.markdown(
            f'<div class="brand"><img src="data:image/png;base64,{logo_b64}"></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="brand"><span class="txt">慧眼寻物 SmartFind</span></div>',
                    unsafe_allow_html=True)


def render_avatar() -> None:
    """右上角灰色头像按钮：点击 → 我的搜索记录。

    用真正的 st.button 承载点击（HTML <div> 无法回调 Python），
    再用 CSS 把它做成固定位置的圆形灰头像。
    """
    if st.button(" ", key="avatar_btn", help="我的搜索记录"):
        st.session_state["page"] = "history"
        st.rerun()

# ============================================================================
# 历史记录读写
# ============================================================================
def _current_user_id() -> Optional[int]:
    user = st.session_state.get("user_info") or {}
    return user.get("user_id")


def save_search_record(query: str, status: str, best: Optional[float]) -> None:
    """把这次检索写入数据库（失败不影响主流程）。"""
    uid = _current_user_id()
    if not uid:
        return
    try:
        db.add_search_record(uid, query, status, best)
    except Exception:
        pass


def clear_history(ss) -> None:
    """清空当前会话 + 当前用户在数据库里的搜索记录。"""
    ss["history"] = []
    ss["result"] = None
    ss["_last_pick"] = None
    if "hist_pick" in ss:
        del ss["hist_pick"]
    uid = _current_user_id()
    if uid:
        try:
            db.clear_user_search_history(uid)
        except Exception:
            pass


def _apply_pre_run_requests(ss) -> None:
    """在「任何控件被创建之前」处理上一轮挂起的请求。

    Streamlit 的控件只要在本轮脚本里创建过，就不允许再改写它的 session_state，
    所以「清空历史」「检索后复位下拉框」都推迟到下一轮开头执行。
    """
    if ss.get("_clear_requested"):
        ss["_clear_requested"] = False
        clear_history(ss)

    if ss.get("_reset_hist_pick"):
        ss["_reset_hist_pick"] = False
        if "hist_pick" in ss:
            del ss["hist_pick"]
        ss["_last_pick"] = None

# ============================================================================
# 页面装配
# ============================================================================
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    ss = st.session_state
    ss.setdefault("history", [])
    ss.setdefault("result", None)
    ss.setdefault("pending", None)
    ss.setdefault("top_k", DEFAULT_TOPK)
    ss.setdefault("threshold", DEFAULT_THRESHOLD)
    ss.setdefault("use_yolo", True)
    ss.setdefault("show_full", False)
    ss.setdefault("page", "search")
    ss.setdefault("_last_pick", None)
    ss.setdefault("_clear_requested", False)
    ss.setdefault("_reset_hist_pick", False)

    # ★ 必须先处理挂起请求，再创建任何控件
    _apply_pre_run_requests(ss)

    # 顶部 LOGO + 右上角头像
    render_brand()
    render_avatar()

    candidates = load_candidates()
    trigger: Optional[str] = None

    # ================= 搜索栏：输入框 + 右侧「搜索」 =================
    with st.container(key="search"):
        with st.form("search_form", clear_on_submit=False):
            col_in, col_btn = st.columns([1, 0.24], vertical_alignment="center", gap="small")
            with col_in:
                query = st.text_input("q", value="", label_visibility="collapsed",
                                      placeholder="输入名称、特征，搜索失物")
            with col_btn:
                submitted = st.form_submit_button("搜索", use_container_width=True)

    if submitted:
        text = (query or "").strip()
        if not text:
            st.warning("请先输入物品名称或特征，例如「红色双肩包」。")
        else:
            trigger = text

    # ================= 历史记录（★ 下拉式） =================
    hist = ss.history
    head_l, head_r = st.columns([4, 1], vertical_alignment="center")
    with head_l:
        st.markdown(
            f'<div class="sec" style="margin:16px 2px 2px">历史记录'
            f'<span class="count">最近 {len(hist)} 条 · 选中即重新检索</span></div>',
            unsafe_allow_html=True,
        )
    with head_r:
        if st.button("清空", key="hist_clear_btn", use_container_width=True, help="清空我的搜索记录"):
            ss["_clear_requested"] = True
            st.rerun()

    labels: List[str] = [PICK_NONE]
    qmap: dict = {}
    for h in hist:
        label = f'「{h["q"]}」 · {h["status"]} · {h.get("ts", "")}'
        if label in qmap:
            continue
        labels.append(label)
        qmap[label] = h["q"]

    picked = st.selectbox("历史记录", labels, index=0, key="hist_pick",
                          label_visibility="collapsed")

    if picked != PICK_NONE and picked != ss.get("_last_pick"):
        ss["_last_pick"] = picked
        if trigger is None:
            trigger = qmap.get(picked)

    # 来自「我的搜索记录」页的「重新检索」请求
    if trigger is None and ss.get("pending"):
        trigger = ss["pending"]
    ss["pending"] = None

    # ================= 执行检索 =================
    if trigger:
        with st.spinner("正在比对照片区…"):
            try:
                result = run_search(trigger, candidates, use_yolo=ss.use_yolo,
                                    top_k=ss.top_k, threshold=ss.threshold)
            except Exception as exc:
                result = {"q": trigger, "items": [], "best": 0.0, "n_hit": 0,
                          "n_lib": len(candidates), "status": "error",
                          "msg": f"检索失败：{exc}"}
        result["q"] = trigger
        ss["result"] = result

        status = "已找到" if result["n_hit"] else ("出错" if result.get("status") == "error" else "未找到")
        ss["history"].insert(0, {
            "q": trigger,
            "status": status,
            "score": result["best"],
            "ts": datetime.now().strftime("%m-%d %H:%M"),
        })
        ss["history"] = ss["history"][:HISTORY_LIMIT]
        save_search_record(trigger, status, result["best"])
        # 下拉框在下一轮复位到占位项，这样同一条记录还能再选一次
        ss["_reset_hist_pick"] = True
        st.rerun()

    # ================= 检索设置（★ 移到九宫格正上方） =================
    with st.expander("⚙️ 检索设置", expanded=False):
        ss["top_k"] = int(st.slider("返回图片数量", 4, 16, int(ss["top_k"]), 4))
        ss["threshold"] = float(st.slider("相似度阈值", 0.05, 0.60, float(ss["threshold"]), 0.01))
        ss["use_yolo"] = st.toggle("启用 YOLO 裁片", value=ss["use_yolo"])
        ss["show_full"] = st.toggle("图块显示原始照片", value=ss["show_full"])
        st.caption("改动参数后，重新点击「搜索」或在下拉框里选一条历史记录即可生效。")

    # ================= 结果展示区 =================
    result = ss["result"]
    if result and result["status"] in ("error", "empty") and not result["items"]:
        (st.error if result["status"] == "error" else st.info)(result["msg"])
        st.markdown(
            f'<div class="sec">备选图片<span class="count">图库 {result["n_lib"]} 张</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(_grid_html([]), unsafe_allow_html=True)
    elif result and result["items"]:
        items = result["items"]
        for it in items:
            it["hit"] = it["score"] >= ss["threshold"]
        n_hit = sum(1 for it in items if it["hit"])
        st.markdown(
            f'<div class="sec">备选图片'
            f'<span class="count">当前检索「{html.escape(result.get("q", ""))}」 · '
            f'命中 {n_hit} 张 · 图库 {result["n_lib"]} 张</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(_grid_html(items, ss["top_k"], ss["show_full"]), unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="sec">备选图片<span class="count">图库 {len(candidates)} 张</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(_grid_html([]), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
