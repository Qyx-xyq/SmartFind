# -*- coding: utf-8 -*-
"""【归档】结果缩略图精定位（locate_object 体系）—— 未接入运行链路。

原位于根目录 YOLO.py 第 450~642 行，因无任何调用方而移出主链路。
功能：为检索结果生成「只裁出物体本体」的缩略图，四级兜底
      GD(已移除) -> YOLO 严格框 -> CLIP 滑窗 -> 整图。
重要：只影响展示，不影响检索打分与命中判定。

若要重新接入，注意：
  1. GroundingDINO 已删除，第一级兜底需去掉；
  2. 依赖 _box_iou / _nms_boxes（已随 GD 一并删除），需自行补回。
"""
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
