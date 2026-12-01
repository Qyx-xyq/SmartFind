"""
图库体检脚本
------------
回答一个问题：我现在这批图，够不够做失物检索的评测和演示？

检查项：
    1. 图片数量、分辨率（太小 CLIP 认不出，监控远景尤其吃亏）
    2. 损坏 / 打不开的文件
    3. 完全重复的图片（md5 相同）
    4. YOLO 检出的物体类别分布（能看出图库到底是「监控失物」还是「随便堆的图」）
    5. 目标失物类别的覆盖情况：每一类有几张正样本，够不够
    6. 负样本估算：没有任何目标物品的图有几张

用法（项目根目录）：
    python scripts/check_library.py
    python scripts/check_library.py --dir data/images --conf 0.10
    python scripts/check_library.py --dump        # 额外导出每张图检出明细到 CSV

退出码：0 = 体检通过；1 = 存在明显缺口
"""
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

from config import IMAGE_DIR, YOLO_WEIGHTS, YOLO_CONF

# ---------------------------------------------------------------- 判定标准（可自行调整）
MIN_PER_TARGET = 4      # 每个失物类别至少几张正样本（建议覆盖不同角度/距离）
MIN_NEGATIVE = 6        # 至少几张「啥也没有」的负样本
MIN_TOTAL = 25          # 图库总数下限
MIN_SIDE = 160          # 短边小于这个像素，CLIP 基本认不出

# 目标失物 -> COCO 里能检测到的对应类别
# 注意：钥匙、校园卡、雨伞以外的多数小物件不在 COCO 80 类里，
#       YOLO 检不出不代表图里没有，这类只能靠人工标注。
TARGETS = {
    "背包":     ["backpack", "handbag"],
    "行李箱":   ["suitcase"],
    "雨伞":     ["umbrella"],
    "水杯/瓶子": ["cup", "bottle", "wine glass"],
    "手机":     ["cell phone"],
    "书本":     ["book"],
    "笔记本电脑": ["laptop"],
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def scan_images(d: Path):
    out = []
    for ext in IMAGE_EXTS:
        out.extend(d.glob(f"*{ext}"))
        out.extend(d.glob(f"*{ext.upper()}"))
    return sorted(set(out))


def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(IMAGE_DIR), help="图库目录")
    ap.add_argument("--conf", type=float, default=YOLO_CONF, help="YOLO 置信度阈值")
    ap.add_argument("--dump", action="store_true", help="导出每张图检出明细 CSV")
    args = ap.parse_args()

    lib = Path(args.dir)
    if not lib.is_dir():
        raise SystemExit(f"目录不存在：{lib}")

    files = scan_images(lib)
    print("=" * 72)
    print(f"图库体检：{lib}")
    print("=" * 72)

    if not files:
        print("❌ 图库里一张图都没有。先把图片拷进来。")
        raise SystemExit(1)

    # ---------------- 1. 尺寸与可读性 ----------------
    print(f"\n[1] 基本检查：共 {len(files)} 张图")
    bad, small = [], []
    sizes = []
    for p in files:
        try:
            with Image.open(p) as im:
                w, h = im.size
            sizes.append((w, h))
            if min(w, h) < MIN_SIDE:
                small.append((p.name, w, h))
        except Exception as e:
            bad.append((p.name, str(e)[:40]))

    if bad:
        print(f"  ❌ {len(bad)} 张打不开：")
        for n, e in bad[:5]:
            print(f"     {n}  ({e})")
    else:
        print("  ✅ 全部可正常读取")

    if sizes:
        w_avg = sum(s[0] for s in sizes) // len(sizes)
        h_avg = sum(s[1] for s in sizes) // len(sizes)
        print(f"  分辨率：平均 {w_avg}×{h_avg}，最小短边 {min(min(s) for s in sizes)}px")
    if small:
        print(f"  ⚠️  {len(small)} 张短边 < {MIN_SIDE}px，CLIP 可能认不出："
              f" {', '.join(n for n, _, _ in small[:4])}")

    # ---------------- 2. 重复图 ----------------
    print("\n[2] 重复检查")
    by_hash = defaultdict(list)
    for p in files:
        try:
            by_hash[md5_of(p)].append(p.name)
        except OSError:
            continue
    dup_groups = [v for v in by_hash.values() if len(v) > 1]
    if dup_groups:
        print(f"  ⚠️  发现 {len(dup_groups)} 组重复（内容完全相同）：")
        for g in dup_groups[:5]:
            print(f"     {' = '.join(g)}")
    else:
        print("  ✅ 无重复图")

    # ---------------- 3. YOLO 类别分布 ----------------
    print(f"\n[3] 内容检查（YOLO conf={args.conf}，约需几秒）")
    from ultralytics import YOLO
    model = YOLO(str(YOLO_WEIGHTS))

    per_image = {}          # 文件名 -> {类别: 最高置信度}
    class_count = Counter()
    for p in files:
        try:
            r = model(str(p), conf=args.conf, verbose=False)[0]
        except Exception:
            per_image[p.name] = {}
            continue
        found = {}
        for b in r.boxes:
            cname = r.names[int(b.cls)]
            conf = float(b.conf)
            found[cname] = max(found.get(cname, 0.0), conf)
        per_image[p.name] = found
        for cname in found:
            class_count[cname] += 1

    print(f"  检出的类别（按出现图片数排序，前 12）：")
    if class_count:
        for cname, n in class_count.most_common(12):
            print(f"     {cname:<16} {n:>3} 张")
    else:
        print("     (什么都没检出)")

    # ---------------- 4. 目标失物覆盖 ----------------
    print("\n[4] 失物类别覆盖（判定标准：每类 ≥ "
          f"{MIN_PER_TARGET} 张正样本）")
    print(f"  {'失物':<12} {'对应COCO类':<28} {'命中张数':>8}  状态")
    print("  " + "-" * 64)
    hit_total = 0
    gaps = []
    for zh, coco in TARGETS.items():
        n = sum(1 for p in files if any(c in per_image.get(p.name, {}) for c in coco))
        hit_total += n
        if n >= MIN_PER_TARGET:
            status = "✅ 够"
        elif n > 0:
            status = f"⚠️  差 {MIN_PER_TARGET - n} 张"
            gaps.append(zh)
        else:
            status = "❌ 没有"
            gaps.append(zh)
        print(f"  {zh:<12} {'/'.join(coco):<28} {n:>8}  {status}")

    # ---------------- 5. 负样本估算 ----------------
    all_target_cls = {c for v in TARGETS.values() for c in v}
    negatives = [p.name for p in files
                 if not any(c in per_image.get(p.name, {}) for c in all_target_cls)]
    print(f"\n[5] 负样本（图中不含任何目标失物）：{len(negatives)} 张"
          f"  {'✅ 够' if len(negatives) >= MIN_NEGATIVE else f'⚠️  建议 ≥ {MIN_NEGATIVE} 张'}")

    # ---------------- 6. 总结 ----------------
    print("\n" + "=" * 72)
    print("体检结论")
    print("=" * 72)
    problems = []
    if len(files) < MIN_TOTAL:
        problems.append(f"图库总数 {len(files)} 张，建议 ≥ {MIN_TOTAL} 张")
    if gaps:
        problems.append(f"缺正样本的类别：{', '.join(gaps)}")
    if len(negatives) < MIN_NEGATIVE:
        problems.append(f"负样本只有 {len(negatives)} 张，建议 ≥ {MIN_NEGATIVE} 张")
    if bad:
        problems.append(f"{len(bad)} 张图打不开")
    if dup_groups:
        problems.append(f"{len(dup_groups)} 组重复图")

    if problems:
        print("⚠️  还没到位：")
        for i, s in enumerate(problems, 1):
            print(f"   {i}. {s}")
        print("\n补图建议：把目标物品放在教室/图书馆桌上，手机举高从斜上方拍，")
        print("每样东西拍近/中/远三个距离；另外拍几张「同样的桌子但空着」当负样本。")
    else:
        print("✅ 图库已达标，可以开始标注 data/eval_labels.csv 了。")

    print(f"\n注：钥匙、校园卡、证件等小物件不在 COCO 80 类里，YOLO 检不出属正常，"
          f"\n    这类图需要你人工标注时特别留意。")

    # ---------------- 7. 可选导出 ----------------
    if args.dump:
        out = Path(args.dir).parent / "library_scan.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["image", "yolo_detected", "hit_targets"])
            for p in files:
                found = per_image.get(p.name, {})
                hits = [zh for zh, coco in TARGETS.items()
                        if any(c in found for c in coco)]
                s = "; ".join(f"{k}:{v:.2f}" for k, v in
                              sorted(found.items(), key=lambda x: -x[1]))
                w.writerow([p.name, s, "; ".join(hits)])
        print(f"\n明细已导出：{out}")

    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
