# -*- coding: utf-8 -*-
<<<<<<< HEAD
"""兼容转发壳 —— 真正实现已合并到根目录 YOLO.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.detector），
本文件保留下来，仅把符号从 YOLO.py 转发出去。检测算法改动请编辑 YOLO.py。
"""
from YOLO import (  # noqa: F401
    YOLODetector, ITEM_CLASSES, DISPLAY_ITEM_CLASSES, SCENE_CLASSES, YOLO_KWARGS,
)
=======
"""YOLO 算法总入口（目标检测 + 裁剪 + 结果精定位 + GroundingDINO）
====================================================================
本项目所有「看图找框」侧算法改动都集中在本文件，直接编辑这里即可。
（core/detector.py、core/locator.py、core/gd_detector.py 现在只是转发到本文件的
  兼容壳，以免改动已定稿的网页 —— 网页只认 core.* 的导入路径。）

包含三部分：
  1. YOLODetector —— YOLOv8 检测与裁剪（imgsz1280 / conf0.15 / 物品白名单 /
     家具黑名单，消融实验 mAP 0.256→0.530 的召回链路）
  2. 物体精定位 —— locate_object / clip_slide_locate：结果缩略图「只裁出物体本体」
     （GD → YOLO 严格框 → CLIP 滑窗 → 整图四级），只影响展示不影响打分
  3. GroundingDinoDetector —— 开放词汇检测（水杯类视觉预过滤，解决小物体/家具误检）
"""
<<<<<<<< HEAD:YOLO.py
import os

# Mac OpenMP 库冲突规避，必须放最前
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path

from PIL import Image
from ultralytics import YOLO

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


class YOLODetector:
    def __init__(self, model_path="models/yolov8n.pt", conf_threshold=0.15,
                 min_size=32, imgsz=None, classes=None):
        """
        :param model_path: 模型路径，如 'models/yolov8n.pt'
        :param conf_threshold: 置信度阈值，监控场景建议 0.15 宁多勿漏
        :param min_size: 最小裁剪尺寸（像素），太小的框无意义直接过滤
        :param imgsz: 推理分辨率，4K 监控图建议 1280；None = 默认 640
        :param classes: 只检测指定 COCO 类 id 列表；None = 全类（检索排序用）
========
YOLO 模块，物体识别裁切，提高物品识别的准确性
秦宇霄负责

注意：本类目前只返回裁剪后的 PIL 图像列表，不返回边界框坐标。
若后续需要在原图上画候选框（需求文档 3.3 的「结果可视化」），
应把 detect_and_crop 改为同时返回 (crop, bbox, conf)，改动点在本文件。
"""
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import YOLO_WEIGHTS, YOLO_CONF, YOLO_MIN_SIZE

class YOLODetector:
    def __init__(self, model_path=None, conf_threshold=YOLO_CONF, min_size=YOLO_MIN_SIZE):
        """
        初始化 YOLO 检测器
        :param model_path: 模型路径，默认取 config.YOLO_WEIGHTS（models/yolov8n.pt）
        :param conf_threshold: 置信度阈值。监控场景建议调低（如 0.15），宁可错杀不可放过
        :param min_size: 最小裁剪尺寸（像素）。太小的框（如 10x10）没意义，直接过滤
>>>>>>>> origin/main:core/detector.py
        """
        model_path = model_path or YOLO_WEIGHTS
        print(f"正在加载 YOLO 模型: {model_path} ...")
        self.model = YOLO(str(model_path))
        self.conf_threshold = conf_threshold
        self.min_size = min_size
        self.imgsz = imgsz
        self.classes = classes

    def detect_and_crop(self, image_path, exclude_scene=True) -> list:
        """全类检测 + 裁剪（检索排序链路用，保证召回）。

        :param exclude_scene: 默认 True，排除椅子/桌子等场景家具类；
                              这些类在教室监控图里无处不在，形状巧合会造成误报。
        :return: [PIL.Image, ...] 按置信度降序的裁片列表
        """
        results = self.model(image_path, conf=self.conf_threshold,
                             imgsz=self.imgsz, classes=self.classes, verbose=False)

        crops_pil = []
        for result in results:
            boxes_all = result.boxes.xyxy.cpu().numpy()
            cls_all = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            order = confs.argsort()[::-1]  # 置信度降序，截断 Top-N 留最可靠的框

            img = Image.open(image_path).convert("RGB")
            for i in order:
                if exclude_scene and int(cls_all[i]) in SCENE_CLASSES:
                    continue  # 跳过椅子/桌子/沙发等家具，从源头消除误报
                x1, y1, x2, y2 = map(int, boxes_all[i])
                if (x2 - x1) < self.min_size or (y2 - y1) < self.min_size:
                    continue
                crops_pil.append(img.crop((x1, y1, x2, y2)))

        print(f"[YOLO] {os.path.basename(str(image_path))} 提取 {len(crops_pil)} 个候选子图"
              f"（{'已排除家具类' if exclude_scene else '含家具类'}）")
        return crops_pil

<<<<<<<< HEAD:YOLO.py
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
# 二、GroundingDINO 开放词汇目标检测（用文字找图中物体）
# ============================================================================
# 模型：IDEA-Research/grounding-dino-tiny（魔搭下载，本地加载，无需联网/API key）
# 注意：本文件在根目录，模型路径 = 项目根/models/（原 gd_detector.py 在 core/ 下多一层 parent）
_MODEL_DIR = Path(__file__).resolve().parent / "models" / "grounding-dino-tiny"


def _box_iou(a, b):
    """两个 (x1,y1,x2,y2) 框的 IoU，用于多框去重。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_boxes(items, iou_thresh=0.5):
    """items: [(box, score, label), ...] 按分数降序，返回去重叠后的列表。
    去重判据：① IoU 高（同一物体的近似框）；② 小框几乎完全落在已保留框内
    （同一物体被大小两个框重复框出，如背包 score 不同的嵌套框）。
    """
    kept = []
    for box, score, label in items:
        dup = False
        for kb, _, _ in kept:
            if _box_iou(box, kb) > iou_thresh:
                dup = True
                break
            # 嵌套判断：交集占较小框面积 > 0.7 → 同一物体
            ix1, iy1 = max(box[0], kb[0]), max(box[1], kb[1])
            ix2, iy2 = min(box[2], kb[2]), min(box[3], kb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_self = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            area_kept = max(1, (kb[2] - kb[0]) * (kb[3] - kb[1]))
            if inter / min(area_self, area_kept) > 0.7:
                dup = True
                break
        if not dup:
            kept.append((box, score, label))
    return kept


class GroundingDinoDetector:
    def __init__(self, model_dir=None, device=None):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        model_dir = str(model_dir or _MODEL_DIR)
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_dir, local_files_only=True).to(self.device)
        self.model.eval()

    def detect(self, image, text_labels, box_threshold=0.25, text_threshold=0.25):
        """用文字标签检测图中物体。
        :param image: PIL.Image 或图片路径
        :param text_labels: 文字列表，如 ["a cup", "a water bottle"]
        :return: [(PIL裁片, (x1,y1,x2,y2), 置信度, 标签), ...] 按置信度降序
        """
        import torch
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")
        W, H = image.size  # 原图尺寸，用于把框坐标还原
        # 限制输入分辨率：GD 内部会 resize 到 800~1333，传超大图只会白占内存。
        # 缩小到最长边 1600，框坐标再按比例还原到原图。
        max_side = 1600
        if max(W, H) > max_side:
            scale = max_side / max(W, H)
            small = image.resize((int(W * scale), int(H * scale)), Image.BILINEAR)
        else:
            scale = 1.0
            small = image
        # GroundingDINO 要求句号结尾（官方约定）
        text = ". ".join(t.strip() for t in text_labels) + "."
        with torch.no_grad():
            inputs = self.processor(images=small, text=text, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            results = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids,
                threshold=box_threshold, text_threshold=text_threshold,
                target_sizes=[small.size[::-1]],
            )[0]
            # 及时释放张量，防止连续推理累积撑爆 MPS 内存
            del inputs, outputs
            if self.device == "mps":
                torch.mps.empty_cache()
        out = []
        for box, score, label in zip(results["boxes"], results["scores"], results["text_labels"]):
            # 框坐标从缩小图还原到原图
            bx1, by1, bx2, by2 = box.tolist()
            bx1, by1, bx2, by2 = bx1 / scale, by1 / scale, bx2 / scale, by2 / scale
            x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = image.crop((x1, y1, x2, y2))
            out.append((crop, (x1, y1, x2, y2), float(score), label))
        out.sort(key=lambda x: -x[2])
        return out

    def detect_object(self, image, text_labels, box_threshold=0.25,
                      text_threshold=0.25, min_conf=0.38, max_aspect=0.85):
        """高层接口：检测并挑出"竖直瘦长的真实物体"（杯子/瓶子/手机等）。

        教室监控图里 GroundingDINO 常把椅背误检成 thermos/cup，但这些误检框
        是"宽扁的方块"(宽高比≈1)，而真实杯子/瓶子是"竖直长条"(宽高比<0.8)。
        用 min_conf + max_aspect 组合过滤，能干净地去除家具误检。

        :return: (最佳裁片, 框, 置信度, 标签) 或 None
        """
        results = self.detect(image, text_labels, box_threshold, text_threshold)
        for crop, box, score, label in results:
            w, h = box[2] - box[0], box[3] - box[1]
            aspect = w / max(1, h)
            if score < min_conf:
                continue
            if aspect > max_aspect:
                continue  # 宽扁 → 椅背/桌面误检，跳过
            return crop, box, score, label
        return None

    def detect_all_objects(self, image, text_labels, box_threshold=0.25,
                           text_threshold=0.25, min_conf=0.35, max_aspect=1.2,
                           iou_thresh=0.5, max_objects=12):
        """检测图中【所有】目标（不再只取第一个），用于一张图里多个同类物体全裁出。

        与 detect_object 的区别：收集全部合格框 → NMS 去重 → 按置信度降序返回。
        仍保留 min_conf + max_aspect 过滤椅背/桌面误检。

        :return: [(裁片, (x1,y1,x2,y2), 置信度, 标签), ...] 按置信度降序，最多 max_objects 个
        """
        results = self.detect(image, text_labels, box_threshold, text_threshold)
        qualified = []
        for crop, box, score, label in results:
            if score < min_conf:
                continue
            w, h = box[2] - box[0], box[3] - box[1]
            if w / max(1, h) > max_aspect:
                continue  # 宽扁 → 椅背/桌面误检，跳过
            qualified.append((box, score, label))
        # NMS 去重：同一物体被多个同义词重复框出时只留一个
        kept = _nms_boxes(qualified, iou_thresh=iou_thresh)
        out = []
        for box, score, label in kept[:max_objects]:
            x1, y1, x2, y2 = box
            crop = image.crop((x1, y1, x2, y2)) if not isinstance(image, (str, Path)) \
                else Image.open(image).convert("RGB").crop((x1, y1, x2, y2))
            out.append((crop, box, score, label))
        return out


# ============================================================================
# 三、物体精定位（结果缩略图：只裁出物体本体）
# ============================================================================
# GroundingDINO 全局缓存：模型只加载一次；每个(图,词)的检测结果缓存，避免重复推理
_GD = None
_GD_CACHE: dict = {}

# 磁盘缓存：把每张图的 GD 检测结果存成 JSON，预生成后网页直接读，
# 不再逐张跑推理 —— 既解决 8GB 内存下搜水杯 OOM，又把十几秒→秒级。
_GD_CACHE_FILE = Path(__file__).resolve().parent / "data" / ".gd_cache_v2.json"
_GD_DISK = None


def _load_gd_disk():
    """懒加载 GD 磁盘缓存（json: {"水杯|<图路径>": [box, score, label] 或 null}）。"""
    global _GD_DISK
    if _GD_DISK is None:
        try:
            _GD_DISK = __import__("json").loads(_GD_CACHE_FILE.read_text(encoding="utf-8")) \
                if _GD_CACHE_FILE.exists() else {}
        except Exception:
            _GD_DISK = {}
    return _GD_DISK


def _save_gd_disk():
    try:
        _GD_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _GD_CACHE_FILE.write_text(
            __import__("json").dumps(_GD_DISK, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[GD] 缓存写盘失败：{e}")


def get_gd():
    """懒加载 GroundingDINO（12s，全局一次）。失败返回 None 不影响主流程。"""
    global _GD
    if _GD is None:
        try:
            _GD = GroundingDinoDetector()  # 本文件已含该类（原 core.gd_detector）
        except Exception as e:
            print(f"[GD] 加载失败：{e}")
            _GD = False
    return _GD or None


# 中文查询词 → GroundingDINO 英文检测词（开放词汇，聚焦物体本身，不带场景词）
GD_QUERY_MAP = {
    "水杯": ["a cup", "a water bottle", "a thermos"],
    "杯子": ["a cup", "a water bottle", "a thermos"],
    "保温杯": ["a thermos", "a water bottle", "a cup"],
    "书包": ["a backpack", "a bag"],
    "背包": ["a backpack", "a bag"],
    "红书包": ["a red backpack", "a backpack"],
    "红背包": ["a red backpack", "a backpack"],
    "黑背包": ["a black backpack", "a backpack"],
    "黑包": ["a black backpack", "a bag"],
    "手机": ["a cell phone", "a mobile phone", "a smartphone"],
    "电脑": ["a laptop", "a notebook computer"],
    "笔记本": ["a laptop", "a notebook computer"],
    "鼠标": ["a computer mouse", "a mouse"],
    "键盘": ["a keyboard"],
    "雨伞": ["an umbrella"],
    "帽子": ["a hat", "a cap"],
    "钱包": ["a wallet"],
    "钥匙": ["a key", "a set of keys"],
    "书": ["a book", "a notebook"],
    "笔记本": ["a notebook", "a laptop"],
    "眼镜": ["glasses", "eyeglasses"],
    "耳机": ["earphones", "headphones"],
    "手表": ["a watch", "a wristwatch"],
    "笔": ["a pen", "a pencil"],
    "充电宝": ["a power bank", "a portable charger"],
    "相机": ["a camera"],
    "水壶": ["a water bottle", "a thermos", "a cup"],
}

# 形状过滤参数：杯子/瓶子/手机等是竖直瘦长物体（宽高比<0.85）；
# 椅背/桌面误检是宽扁方块（宽高比≈1）。remove_aspect=False 用于非杯类。
GD_ASPECT_STRICT = {"水杯", "杯子", "保温杯"}  # 这些类需要严格宽高比过滤椅背误检


def _decode_gd_cache(v):
    """兼容旧单框格式 [box,score,label] 与新多框格式 [[box,score,label],...]。"""
    if not v:
        return None
    try:
        # 旧格式：[box, score, label]，v[0] 是 4 个数字
        if isinstance(v[0], (list, tuple)) and len(v[0]) == 4 and \
                all(isinstance(x, (int, float)) for x in v[0]):
            return [(tuple(v[0]), v[1], v[2])]
        # 新格式：[[box, score, label], ...]
        out = [(tuple(it[0]), it[1], it[2]) for it in v
               if isinstance(it, (list, tuple)) and len(it) == 3]
        return out or None
    except Exception:
        return None


def gd_detect(query: str, image_path: str, image: Image.Image):
    """用 GroundingDINO 检测查询词对应物体，带内存+磁盘双层缓存（只存框坐标，不存图像）。
    磁盘缓存命中时完全不加载 GD 模型 —— 解决 8GB 机器搜水杯 OOM 且秒级返回。
    :return: [(box, score, label), ...] 或 None（无检出）—— box=(x1,y1,x2,y2)
             注意：无检出必须返回 None 而非 []，search.py 预过滤用 `is not None` 判断。
    """
    ck = (query, image_path)
    if ck in _GD_CACHE:
        return _GD_CACHE[ck]
    # 三个水杯词检测词一致、共用同一份缓存（预热只需跑"水杯"45 张）
    cache_q = "水杯" if query in {"水杯", "杯子", "保温杯"} else query
    # 1) 先查磁盘缓存（命中则无需加载模型/推理）
    disk = _load_gd_disk()
        # 缓存键用文件名而非绝对路径：项目目录移动/换机后缓存仍然有效
    dk = f"{cache_q}|{os.path.basename(str(image_path))}"
    if dk in disk:
        cached = _decode_gd_cache(disk[dk])
        _GD_CACHE[ck] = cached
        return cached
    # 2) 未命中：加载模型并推理
    gd = get_gd()
    if gd is None:
        return None
    labels = GD_QUERY_MAP.get(query)
    if not labels:
        # 未预置的词：从查询词构造通用英文（交给 open-vocab 模型）
        from CLIP import expanded_prompts
        prompts = expanded_prompts(query)
        labels = [p.replace("a photo of ", "").replace("a surveillance camera view of ", "")
                   .split(" in a room")[0].split(" on a desk")[0] for p in prompts[:2]] or [query]
    try:
        strict_aspect = query in GD_ASPECT_STRICT
        # 宽高比过滤只对水杯类有意义（挡椅背误检成杯子）；背包/书/电脑等
        # 本身就是宽扁物体，放宽到 2.5，否则会把真实背包框掉。
        res = gd.detect_all_objects(image, labels,
                                    min_conf=0.25, max_aspect=0.85 if strict_aspect else 2.5)
        # 只缓存轻量结果（框/分数/标签），不缓存 PIL 裁片，避免 45 张图撑爆内存
        cached = [(b, s, l) for _, b, s, l in res] or None
    except Exception as e:
        print(f"[GD] 检测失败 {image_path}: {e}")
        cached = None
    _GD_CACHE[ck] = cached
    disk[dk] = [[list(b), s, l] for b, s, l in cached] if cached else None
    _save_gd_disk()
    # 同步写"水杯" canonical 键，保证三个词互通
    if cache_q != query:
        disk[f"{cache_q}|{image_path}"] = disk[dk]
    return cached


def _windows(img: Image.Image, scales, step_frac):
    W, H = img.size
    out = []
    for s in scales:
        w, h = int(W * s), int(H * s)
        if w < 48 or h < 48:
            continue
        sx = max(1, int(w * step_frac))
        sy = max(1, int(h * step_frac))
        for y in range(0, H - h + 1, sy):
            for x in range(0, W - w + 1, sx):
                out.append((x, y, x + w, y + h))
    return out


def _best_window(matcher, query_tf, img, scales, step_frac, region=None):
    if region:
        rx1, ry1, rx2, ry2 = region
        sub = img.crop(region)
        wins = _windows(sub, scales, step_frac)
        boxes = [(rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2) for x1, y1, x2, y2 in wins]
        crops = [sub.crop(b) for b in wins]
    else:
        boxes = _windows(img, scales, step_frac)
        crops = [img.crop(b) for b in boxes]
    if not crops:
        return None, -1.0
    feats = matcher.encode_images(crops).cpu()
    sims = (query_tf @ feats.T).squeeze(0).tolist()
    best = max(range(len(sims)), key=lambda i: sims[i])
    return boxes[best], float(sims[best])


def clip_slide_locate(matcher, query_tf, img: Image.Image):
    """CLIP 多尺度滑窗 coarse-to-fine 定位（YOLO 漏检小物体时兜底）。
    :return: (PIL.Image 裁剪, box, score)
    """
    W, H = img.size
    # coarse：全图多尺度，覆盖各种物体尺寸
    b1, s1 = _best_window(matcher, query_tf, img,
                          (0.15, 0.25, 0.35, 0.5), 0.5)
    if b1 is None:
        return img, (0, 0, W, H), 0.0
    # fine：在粗框内用更大尺度比例滑窗，收紧到物体本体
    b2, s2 = _best_window(matcher, query_tf, img,
                          (0.3, 0.5, 0.7), 0.3, region=b1)
    box = b2 or b1
    x1, y1, x2, y2 = box
    # 保险：太小的框（<6% 边长）扩大一点，避免裁到碎片
    min_side = 0.06 * min(W, H)
    if x2 - x1 < min_side or y2 - y1 < min_side:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw = max(x2 - x1, min_side) / 2
        hh = max(y2 - y1, min_side) / 2
        box = (int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh))
    return img.crop(box), box, s2


# 多目标展示配色（固定不依赖主题）
_MULTI_COLORS = [(230, 40, 40), (30, 120, 230), (20, 160, 90),
                 (240, 150, 20), (150, 60, 200), (20, 170, 180)]


def _draw_boxed_image(image: Image.Image, boxes, labels=None):
    """在原图上画框 + 序号，返回带框的缩略图（不改动原图）。"""
    from PIL import ImageDraw, ImageFont
    ann = image.copy()
    draw = ImageDraw.Draw(ann)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    W, H = image.size
    lw = max(2, int(min(W, H) * 0.004))
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        color = _MULTI_COLORS[i % len(_MULTI_COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=lw)
        tag = str(i + 1)
        tx, ty = max(0, x1), max(0, y1 - 30)
        draw.rectangle((tx, ty, tx + 34, ty + 32), fill=color)
        draw.text((tx + 8, ty + 2), tag, fill=(255, 255, 255), font=font)
    return ann


def _compose_multi_result(image: Image.Image, boxes, crops, pad=10):
    """把「画框原图 + 各物体单独裁片」拼成一张结果图，供网页塞进单个缩略图位。

    上半部分：原图画框编号（缩放展示有几个、在哪）；
    下半部分：每个物体的单独裁片，下方标对应序号。
    """
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    n = len(crops)
    cell = 240                       # 每个裁片单元格宽
    cols = min(n, 4)
    rows = max(1, (n + cols - 1) // cols)
    grid_w = cols * cell
    # 顶部画框图：缩放到网格宽度
    ann = _draw_boxed_image(image, boxes)
    aw, ah = ann.size
    disp_w = grid_w
    disp_h = int(ah * disp_w / aw)
    ann = ann.resize((disp_w, disp_h))
    # 每个裁片缩放到单元格内（保持比例）
    thumb_h = 240
    cells = []
    for i, c in enumerate(crops):
        cw, ch = c.size
        s = min((cell - 2 * pad) / cw, (thumb_h - 34) / ch)
        t = c.resize((max(1, int(cw * s)), max(1, int(ch * s))))
        cells.append((i, t))
    grid_h = rows * thumb_h
    header = 34                      # 顶部标题行，避免文字压在画框图上
    canvas = Image.new("RGB", (grid_w, header + disp_h + grid_h + 8), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 6), f"Found {n} objects", fill=(30, 60, 100), font=font)
    canvas.paste(ann, (0, header))
    for i, t in cells:
        r, cidx = divmod(i, cols)
        ox = cidx * cell
        oy = header + disp_h + r * thumb_h
        # 单元格底色 + 序号
        draw.rectangle((ox + 2, oy + 2, ox + cell - 2, oy + thumb_h - 2),
                       fill=(255, 255, 255), outline=(210, 218, 228), width=1)
        px = ox + (cell - t.width) // 2
        py = oy + 4
        canvas.paste(t, (px, py))
        color = _MULTI_COLORS[i % len(_MULTI_COLORS)]
        draw.rectangle((ox + 6, oy + thumb_h - 34, ox + 38, oy + thumb_h - 6), fill=color)
        draw.text((ox + 14, oy + thumb_h - 33), str(i + 1),
                  fill=(255, 255, 255), font=font)
    return canvas


def locate_object(matcher, query_tf, detector, image_path, image: Image.Image,
                  query: str = "", **kwargs):
    """结果缩略图裁剪主入口。

    优先级：GroundingDINO（开放词汇，框准小物体）→ YOLO 严格框 → CLIP 滑窗 → 整图。
    只影响展示缩略图，不影响检索打分与命中判定。

    :return: (PIL.Image 裁剪结果, source: str)
             source ∈ {"gd", "yolo", "clip_slide", "full"}
    """
    # 1) GroundingDINO 开放词汇检测（全类别启用：搜什么→用文字去图里找什么）。
    #    - 检出 1 个：直接裁本体（和原行为一致）；
    #    - 检出多个：原图画框编号 + 各物体单独裁片拼成一张结果图。
    if query:
        res = gd_detect(query, image_path, image)
        if res:
            W, H = image.size
            boxes, crops = [], []
            for box, score, label in res:
                x1, y1, x2, y2 = box
                # 外扩 5%，让物体边缘完整（不至于被切掉边）
                mx, my = int(0.05 * (x2 - x1)), int(0.05 * (y2 - y1))
                box2 = (max(0, x1 - mx), max(0, y1 - my),
                        min(W, x2 + mx), min(H, y2 + my))
                boxes.append(box2)
                crops.append(image.crop(box2))
            if len(boxes) == 1:
                return crops[0], "gd"
            return _compose_multi_result(image, boxes, crops), "gd_multi"

    W, H = image.size
    # 2) YOLO 严格物品框
    try:
        items = detector.detect_items(image_path, strict=True, min_conf=0.30)
    except Exception:
        items = []
    if items:
        best, best_area = None, 0
        for crop, cls in items:
            area = crop.size[0] * crop.size[1]
            if area > best_area:
                best_area, best = area, crop
        if best_area / max(1, W * H) >= 0.05:
            return best, "yolo"

    # 3) CLIP 滑窗兜底
    try:
        crop, box, score = clip_slide_locate(matcher, query_tf, image)
        if crop is not None and score >= 0.315:
            return crop, "clip_slide"
    except Exception:
        pass

    # 4) 整图兜底
    return image, "full"
========
# ================= 本地测试 =================
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from config import CROP_DIR, IMAGE_DIR

    # 实例化检测器（调整 conf_threshold 可以控制框的多少）
    detector = YOLODetector(conf_threshold=0.1)

    # 测试图片：默认取图库第一张
    samples = sorted(IMAGE_DIR.glob("*.jpg"))
    if not samples:
        raise SystemExit(f"图库为空：{IMAGE_DIR}")
    test_img = samples[0]

    # 获取裁剪结果
    cropped_images = detector.detect_and_crop(str(test_img))

    # 把切出来的图保存到 data/crops 看看效果
    for i, cropped_image in enumerate(cropped_images, 1):
        out = CROP_DIR / f"{test_img.stem}_crop{i}.jpg"
        cropped_image.save(out)
        print(f"已保存 {out}")
>>>>>>>> origin/main:core/detector.py
>>>>>>> origin/main
