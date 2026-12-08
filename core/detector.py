# -*- coding: utf-8 -*-
"""YOLOv8 候选区域检测与裁剪（M4）
==================================
原为根目录 YOLO.py 的前半部分，现归位到算法层。

检索排序链路：detect_and_crop —— 全类检测、排除家具类、按置信度降序裁剪。
结果展示链路：detect_items  —— 只返回失物白名单内的裁片与类别名。

水杯预过滤：cup_prefilter_lookup 读取离线预判表 data/cup_prefilter.json。
注意：该表是 GroundingDINO 在另一台机器上对固定图库跑出的**离线结果快照**，
      不是本项目的检测模型。本机不再加载 GroundingDINO。
      未收录的图（新上传的图）返回 None，语义为「未判定」。
"""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json

from PIL import Image
from ultralytics import YOLO

from config import YOLO_WEIGHTS

# ============================================================================
# 一、YOLOv8 候选区域检测与裁剪
# ============================================================================
# COCO 物品类白名单（展示定位用）：24背包 25雨伞 26手提包 28行李箱 39水瓶
# 40酒杯 41杯子 45碗 63笔记本 64鼠标 66键盘 67手机 73书 75花瓶 77泰迪熊
ITEM_CLASSES = {24, 25, 26, 28, 39, 40, 41, 45, 63, 64, 66, 67, 73, 75, 77}

# 展示定位专用「严格失物白名单」：教室图里 YOLO 常把椅背/桌面误检成
# book(73)/laptop(63)/mouse(64)/keyboard(66)，裁出来就是「家具特写」。
# strict 模式只认真正像失物的实体类，杜绝缩略图截出凳子桌子。
DISPLAY_ITEM_CLASSES = {24, 25, 26, 28, 39, 40, 41, 45, 67, 77}  # 背包/雨伞/手提包/行李箱/水瓶/酒杯/杯子/碗/手机/泰迪熊

# 场景家具类黑名单：椅子/桌子/沙发/床等，教室监控图里无处不在，
# 若当作候选裁片会因为"形状巧合"被 CLIP 误判为失物（如搜手机→椅子靠背 90%）。
# 检索打分和展示定位都排除这些类，从源头去掉"凳子桌子被截出来"。
SCENE_CLASSES = {13, 56, 57, 58, 59, 60, 61, 62}  # bench/chair/couch/potted/bed/dining table/toilet/tv

# 候选框参数（第2步消融验证：imgsz 1280 + conf 0.15）
YOLO_KWARGS = dict(imgsz=1280, conf=0.15)

# ============================================================================
# 查询词 → COCO 类别 id：检索链路按查询收窄检测范围
# ============================================================================
# 目的：教室里 YOLO 会把桌面/椅背误检成 book(73)/laptop(63)/mouse(64)/keyboard(66)，
#       这些不是家具类，SCENE_CLASSES 按类别拦不住，裁片就成了"桌椅特写"。
#       按查询只检测相关类别，这些无关误检框在推理阶段就不会产生。
# 原则：只收录语义明确、无歧义的词；未收录的查询返回 None，
#       退回原「全类检测 + 家具黑名单」链路，保证召回不倒退。
QUERY_CLASSES = {
    # ---- 背包族 ----
    "背包": [24], "书包": [24], "双肩包": [24],
    "黑背包": [24], "红背包": [24], "黑书包": [24], "红书包": [24],
    # ---- 杯瓶族 ----
    "水杯": [39, 40, 41], "杯子": [41], "保温杯": [39, 41],
    "水瓶": [39], "水壶": [39], "矿泉水": [39], "瓶子": [39],
    # ---- 手机 ----
    "手机": [67], "电话": [67],
}


def classes_for_query(query):
    """把中文查询映射到 COCO 类别 id 列表；无映射返回 None（表示走全类）。

    采用最长子串匹配，使"红色双肩包"这类带修饰的查询也能命中"双肩包"。
    """
    q = str(query or "").strip()
    if not q:
        return None
    best = None
    for key in QUERY_CLASSES:
        if key in q and (best is None or len(key) > len(best)):
            best = key
    return QUERY_CLASSES[best] if best else None


class YOLODetector:
    def __init__(self, model_path=None, conf_threshold=0.15,
                 min_size=32, imgsz=None, classes=None):
        """
        :param model_path: 模型路径，默认取 config.YOLO_WEIGHTS（绝对路径，不依赖当前工作目录）
        :param conf_threshold: 置信度阈值，监控场景建议 0.15 宁多勿漏
        :param min_size: 最小裁剪尺寸（像素），太小的框无意义直接过滤
        :param imgsz: 推理分辨率，4K 监控图建议 1280；None = 默认 640
        :param classes: 只检测指定 COCO 类 id 列表；None = 全类（检索排序用）
        """
        model_path = str(model_path or YOLO_WEIGHTS)
        print(f"正在加载 YOLO 模型: {model_path} ...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.min_size = min_size
        self.imgsz = imgsz
        self.classes = classes

    def detect_and_crop(self, image_path, exclude_scene=True, with_stats=False, classes=None):
        """全类检测 + 裁剪（检索排序链路用，保证召回）。

        :param exclude_scene: 默认 True，排除椅子/桌子等场景家具类；
                              这些类在教室监控图里无处不在，形状巧合会造成误报。
        :param with_stats: True 时同时返回统计信息，供上层判断"这张图是不是纯场景图"。
                           默认 False，保持原有调用方式不受影响。
        :param classes: 只检测指定 COCO 类 id 列表；None = 用实例默认值
                        （实例默认值通常也是 None，即全类）。
                        检索链路会按查询词传入收窄后的类别，见 classes_for_query。
        :return: with_stats=False -> [PIL.Image, ...] 按置信度降序的裁片列表
                 with_stats=True  -> (裁片列表, stats)
                 stats 键：n_boxes 检出框总数 / n_scene 家具类框数 /
                          n_small 过小框数 / n_kept 保留裁片数
        """
        use_classes = self.classes if classes is None else classes
        results = self.model(image_path, conf=self.conf_threshold,
                             imgsz=self.imgsz, classes=use_classes, verbose=False)

        crops_pil = []
        n_boxes = n_scene = n_small = 0
        for result in results:
            boxes_all = result.boxes.xyxy.cpu().numpy()
            cls_all = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            order = confs.argsort()[::-1]  # 置信度降序，截断 Top-N 留最可靠的框

            img = Image.open(image_path).convert("RGB")
            for i in order:
                n_boxes += 1
                if exclude_scene and int(cls_all[i]) in SCENE_CLASSES:
                    n_scene += 1
                    continue  # 跳过椅子/桌子/沙发等家具，从源头消除误报
                x1, y1, x2, y2 = map(int, boxes_all[i])
                if (x2 - x1) < self.min_size or (y2 - y1) < self.min_size:
                    n_small += 1
                    continue
                crops_pil.append(img.crop((x1, y1, x2, y2)))

        stats = {"n_boxes": n_boxes, "n_scene": n_scene,
                 "n_small": n_small, "n_kept": len(crops_pil),
                 "narrowed": use_classes is not None}
        print(f"[YOLO] {os.path.basename(str(image_path))} 提取 {len(crops_pil)} 个候选子图"
              f"（{'已排除家具类' if exclude_scene else '含家具类'}；"
              f"{'收窄类别' if use_classes is not None else '全类'}；"
              f"检出 {n_boxes}，家具 {n_scene}，过小 {n_small}）")
        if with_stats:
            return crops_pil, stats
        return crops_pil

    def detect_items(self, image_path, strict=False, min_conf=None) -> list:
        """只返回物品类裁片 + 类别名（结果展示定位用，框准物品本体）。
        :param strict: True 时用「严格失物白名单」，剔除 book/laptop/mouse/keyboard
                       等教室图里极易把家具误检进去的类（展示缩略图专用）。
        :param min_conf: 可选最小置信度，压掉低置信误检框。
        :return: [(PIL.Image, class_name), ...]
        """
        allowed = DISPLAY_ITEM_CLASSES if strict else ITEM_CLASSES
        results = self.model(image_path, conf=self.conf_threshold,
                             imgsz=self.imgsz, verbose=False)
        items = []
        for result in results:
            boxes_all = result.boxes.xyxy.cpu().numpy()
            cls_all = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            order = confs.argsort()[::-1]
            img = Image.open(image_path).convert("RGB")
            for i in order:
                if int(cls_all[i]) not in allowed:
                    continue
                if min_conf is not None and float(confs[i]) < min_conf:
                    continue
                x1, y1, x2, y2 = map(int, boxes_all[i])
                if (x2 - x1) < 16 or (y2 - y1) < 16:
                    continue
                items.append((img.crop((x1, y1, x2, y2)),
                              self.model.names[int(cls_all[i])]))
        return items

# ============================================================================
# 二、水杯离线预判表（原 GroundingDINO 缓存，模型已移除）
# ============================================================================
# 表格式：{"水杯|<图片文件名>": [[box, score, label], ...] 或 null}
# null / 缺键 = 该图判定为「无水杯」或「未判定」，见 cup_prefilter_lookup。
_CUP_PREFILTER_FILE = _ROOT / "data" / "cup_prefilter.json"
_PREFILTER = None
CUP_FILTER_QUERIES = {"水杯", "杯子", "保温杯"}


def _load_prefilter():
    global _PREFILTER
    if _PREFILTER is None:
        try:
            _PREFILTER = json.loads(_CUP_PREFILTER_FILE.read_text(encoding="utf-8")) \
                if _CUP_PREFILTER_FILE.exists() else {}
        except Exception:
            _PREFILTER = {}
    return _PREFILTER


def _decode_prefilter(v):
    """兼容单框 [box,score,label] 与多框 [[box,score,label],...] 两种历史格式。"""
    if not v:
        return None
    try:
        if isinstance(v[0], (list, tuple)) and len(v[0]) == 4 and \
                all(isinstance(x, (int, float)) for x in v[0]):
            return [(tuple(v[0]), v[1], v[2])]
        out = [(tuple(it[0]), it[1], it[2]) for it in v
               if isinstance(it, (list, tuple)) and len(it) == 3]
        return out or None
    except Exception:
        return None


def cup_prefilter_lookup(query: str, image_path) -> bool | None:
    """查水杯离线预判表。三个水杯同义词共用一份结果。

    :return True  = 表中有框，判定「有目标」
            False = 表中有记录但为 null，判定「无目标」
            None  = 表未收录该图（新图），未判定
    """
    if query not in CUP_FILTER_QUERIES:
        return None
    disk = _load_prefilter()
    dk = f"水杯|{os.path.basename(str(image_path))}"
    if dk not in disk:
        return None
    return bool(_decode_prefilter(disk[dk]))
