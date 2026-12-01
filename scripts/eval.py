"""
CLIP 检索效果评测脚本
----------------------
用途：在带标注的小评测集上算 Top-1 / Top-5 / MRR / AUC，
      并对比不同文本策略（模板 / 模板集成 / 对比 softmax）到底哪个更好。

为什么需要它：
    没有评测，改阈值、改模板、换模型都只是「感觉变好了」。
    有了它，每次改动都能得到一个可比的数字。

用法（项目根目录，用 SmartFind 环境）：
    1) 生成标注模板：
         python scripts/eval.py --init
       然后打开 data/eval_labels.csv，把 label 列填成 1（该图含此物品）或 0（不含）。
       留空的行走自动跳过。

    2) 跑评测（单一策略）：
         python scripts/eval.py
         python scripts/eval.py --mode ensemble
         python scripts/eval.py --mode contrast

    3) 一次跑完四种策略并对比：
         python scripts/eval.py --all

标注规模建议：3~5 个查询词 × 每个词 5~10 张图（含正负样本），半小时能填完。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import clip

from config import IMAGE_DIR, DATA_DIR, YOLO_CONF, CLIP_MODEL_NAME
from core.detector import YOLODetector
from core.text_norm import ZH2EN

LABELS_CSV = DATA_DIR / "eval_labels.csv"
INIT_QUERIES = ["背包", "水杯", "手机"]
# ---------------------------------------------------------------- 文本策略
TEMPLATES = {
    "baseline": ["a surveillance camera view of a {q} in a room"],
    "photo": ["a photo of a {q}"],
    "ensemble": [
        "a photo of a {q}.",
        "a cropped photo of a {q}.",
        "a close-up photo of a {q}.",
        "a photo of a small {q}.",
        "a photo of a {q} in a classroom.",
        "a photo of a {q} on a desk.",
        "a surveillance camera view of a {q}.",
        "a {q} left on the floor.",
        "a {q} on a table.",
        "a blurry photo of a {q}.",
        "a photo of the {q}.",
        "a low resolution photo of a {q}.",
    ],
}
NEGATIVES = [
    "an empty classroom", "a chair", "a desk",
    "a wall", "a monitor screen", "a person",
]


def to_english(query: str) -> str:
    """中文查询 -> 英文名词（只处理单个物品词，评测集里应尽量用单词）"""
    if not any('\u4e00' <= c <= '\u9fa5' for c in query):
        return query
    for zh in sorted(ZH2EN, key=len, reverse=True):
        if zh in query:
            return ZH2EN[zh]
    return query


# ---------------------------------------------------------------- 标注模板
def init_labels(queries=None):
    queries = queries or INIT_QUERIES
    images = sorted(p.stem for p in IMAGE_DIR.glob("*.jpg"))
    if not images:
        print(f"图库为空：{IMAGE_DIR}")
        return
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["query", "image", "label"])
        for q in queries:
            for img in images:
                w.writerow([q, img, ""])
    print(f"已生成标注模板：{LABELS_CSV}")
    print(f"共 {len(queries)} 个查询 × {len(images)} 张图 = {len(queries)*len(images)} 行")
    print(f"查询词：{', '.join(queries)}")
    print("只需填需要的行：每个查询挑 8~10 张（含 4 张以上正样本 + 几张负样本）即可，")
    print("label 填 1（有该物品）或 0（没有），留空的自动跳过。")


def load_labels(path=None):
    path = Path(path) if path else LABELS_CSV
    if not path.exists():
        raise SystemExit(f"找不到标注文件：{path}\n先运行：python scripts/eval.py --init")
    data = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = (row.get("label") or "").strip()
            if raw not in ("0", "1"):
                continue
            q = (row["query"] or "").strip()
            img = Path(row["image"].strip()).stem      # 兼容 001 与 001.jpg
            data.setdefault(q, {})[img] = int(raw)
    return data


# ---------------------------------------------------------------- 打分
def build_pool(detector, image_paths):
    """返回 (crops 列表, 所属图片 stem 列表)"""
    pool, owner = [], []
    for p in image_paths:
        try:
            crops = detector.detect_and_crop(str(p)) or []
        except Exception:
            crops = []
        if not crops:
            from PIL import Image
            crops = [Image.open(p).convert("RGB")]
        pool.extend(crops)
        owner.extend([p.stem] * len(crops))
    return pool, owner


def score_by_image(mode, q_en, img_f, owner, model, device):
    """按图片取「该图内最高分 crop」作为该图得分"""
    if mode == "contrast":
        with torch.no_grad():
            feats = clip.tokenize([f"a photo of a {q_en}."] + NEGATIVES).to(device)
            t = model.encode_text(feats)
            t /= t.norm(dim=-1, keepdim=True)
            logits = 100.0 * (t @ img_f.T)
            crop_scores = logits.softmax(dim=0)[0]
    else:
        prompts = [tpl.format(q=q_en) for tpl in TEMPLATES[mode]]
        with torch.no_grad():
            t = model.encode_text(clip.tokenize(prompts).to(device))
            t /= t.norm(dim=-1, keepdim=True)
            t = t.mean(dim=0, keepdim=True)
            t /= t.norm(dim=-1, keepdim=True)
            crop_scores = (t @ img_f.T).squeeze(0)
    crop_scores = crop_scores.cpu().numpy()
    per_img = {}
    for score, stem in zip(crop_scores, owner):
        per_img[stem] = max(per_img.get(stem, -1e9), float(score))
    return per_img


def auc_score(pos, neg):
    """正样本得分高于负样本的比例（Mann-Whitney U 形式，与 sklearn 一致）"""
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(mode, labels, img_f, owner, model, device):
    top1, top5, mrr, aucs, detail = [], [], [], [], []
    for q, truth in labels.items():
        q_en = to_english(q)
        scores = score_by_image(mode, q_en, img_f, owner, model, device)
        # 只在该查询标注过的图片里排名，避免未标注图片干扰
        ranked = sorted(
            ((img, scores.get(img, -1e9)) for img in truth),
            key=lambda x: x[1], reverse=True,
        )
        rank_of_pos = [i + 1 for i, (img, _) in enumerate(ranked) if truth[img] == 1]
        if not rank_of_pos:
            continue
        first = min(rank_of_pos)
        top1.append(1.0 if first == 1 else 0.0)
        top5.append(1.0 if first <= 5 else 0.0)
        mrr.append(1.0 / first)
        pos = [s for img, s in ranked if truth[img] == 1]
        neg = [s for img, s in ranked if truth[img] == 0]
        a = auc_score(pos, neg)
        if a is not None:
            aucs.append(a)
        detail.append((q, first, ranked[0][1], pos[0] if pos else float("nan")))

    if not top1:
        return None
    return {
        "mode": mode,
        "n_query": len(top1),
        "top1": sum(top1) / len(top1),
        "top5": sum(top5) / len(top5),
        "mrr": sum(mrr) / len(mrr),
        "auc": sum(aucs) / len(aucs) if aucs else None,
        "detail": detail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="生成标注模板 CSV")
    ap.add_argument("--mode", default="baseline",
                    choices=list(TEMPLATES) + ["contrast"], help="文本策略")
    ap.add_argument("--all", action="store_true", help="四种策略全部跑并对比")
    ap.add_argument("--model", default=CLIP_MODEL_NAME, help="CLIP 规格，如 ViT-B/16")
    ap.add_argument("--labels", default=None, help="自定义标注文件路径（默认为 data/eval_labels.csv）")
    ap.add_argument("--queries", default=None,
                    help="生成标注模板时的查询词，逗号分隔，如：背包,水杯,雨伞,手机")
    args = ap.parse_args()

    if args.init:
        qs = [s.strip() for s in args.queries.split(",")] if args.queries else None
        init_labels(qs)
        return

    labels = load_labels(args.labels)
    if not labels:
        raise SystemExit("标注文件里没有填写任何 label，先填 data/eval_labels.csv")

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    print(f"评测集：{len(labels)} 个查询，图库 {len(image_paths)} 张，模型 {args.model}\n")

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(args.model, device=device)
    model.eval()

    detector = YOLODetector(conf_threshold=YOLO_CONF)
    pool, owner = build_pool(detector, image_paths)
    with torch.no_grad():
        batch = torch.stack([preprocess(im) for im in pool]).to(device)
        img_f = model.encode_image(batch)
        img_f /= img_f.norm(dim=-1, keepdim=True)
    print(f"模型就绪：{len(pool)} 个候选切片 ({time.time()-t0:.1f}s)\n")

    modes = list(TEMPLATES) + ["contrast"] if args.all else [args.mode]
    results = []
    for m in modes:
        r = evaluate(m, labels, img_f, owner, model, device)
        if r:
            results.append(r)

    print(f"{'策略':<10} {'Top-1':>7} {'Top-5':>7} {'MRR':>7} {'AUC':>7}")
    print("-" * 42)
    for r in results:
        auc = f"{r['auc']:.3f}" if r["auc"] is not None else "  -  "
        print(f"{r['mode']:<10} {r['top1']:>7.3f} {r['top5']:>7.3f} {r['mrr']:>7.3f} {auc:>7}")

    for r in results:
        print(f"\n[{r['mode']}] 每个查询的首个正确结果排名：")
        for q, first, s_top, s_pos in r["detail"]:
            print(f"  {q:<10} rank={first:<3} 榜首分数={s_top:.4f} 正样本分数={s_pos:.4f}")

    if len(results) > 1:
        best = max(results, key=lambda x: (x["top1"], x["mrr"]))
        print(f"\n★ 按 Top-1 最优的策略：{best['mode']}")
    print(f"\n总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
