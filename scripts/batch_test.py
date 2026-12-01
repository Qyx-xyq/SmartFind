"""
批量检索测试脚本（命令行）
--------------------------
遍历图库目录，对每张图跑 YOLO 切片 + CLIP 打分，把切片按分数存盘，方便肉眼验收。

用法（项目根目录）：
    python scripts/batch_test.py ["红色双肩包"]
"""
import os
import sys
import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import IMAGE_DIR, CROP_DIR, YOLO_WEIGHTS, YOLO_CONF, CLIP_THRESHOLD
from core.detector import YOLODetector
from core.matcher import CLIPMatcher

def batch_process_folder(folder_path, text_query):
    print(f"\n📂 正在批量处理文件夹: {folder_path}")
    print(f"🔍 寻找目标: '{text_query}'")

    # 1. 初始化模型
    yolo = YOLODetector(model_path=str(YOLO_WEIGHTS), conf_threshold=YOLO_CONF)
    clip_matcher = CLIPMatcher(threshold=CLIP_THRESHOLD)

    # 2. 获取文件夹内所有图片
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
    
    if not image_paths:
        print("❌ 文件夹里没有找到图片！")
        return

    # 创建输出文件夹，用于保存所有裁剪图
    save_dir = str(CROP_DIR)
    os.makedirs(save_dir, exist_ok=True)

    # 3. 遍历所有图片
    for img_path in image_paths:
        print(f"\n📸 处理图片: {os.path.basename(img_path)}")
        
        # YOLO 切图
        crops = yolo.detect_and_crop(img_path)
        if not crops:
            print("  - YOLO 未检测到任何物体")
            continue
            
        print(f"  - YOLO 切出了 {len(crops)} 个小图，正在交给 CLIP 打分...")
        
        # CLIP 匹配（这里把 top_k 设大一点，比如 100，相当于返回所有结果）
        res = clip_matcher.match_images(text_query, crops, top_k=100)
        
        if res["status"] == "error":
            print(f"  - CLIP 报错: {res['message']}")
            continue
            
        # 4. 保存所有切出来的小图，并在文件名上打上分数
        top_results = res["top_k_results"]
        for i, (crop_img, score) in enumerate(top_results):
            # 把得分乘100取整放在文件名里，方便你直接按分数看
            score_pct = int(score * 100)
            save_name = f"{os.path.basename(img_path).split('.')[0]}_crop{i}_score_{score_pct}.jpg"
            crop_img.save(os.path.join(save_dir, save_name))
            
        print(f"  ✅ 处理完毕，最高分: {res['best_score']:.3f}。所有切片已保存至 {save_dir}")

if __name__ == "__main__":
    # 第一个参数是查询词，缺省用英文（词典/翻译都不参与，最稳）
    query = sys.argv[1] if len(sys.argv) > 1 else "red backpack"
    batch_process_folder(str(IMAGE_DIR), query)