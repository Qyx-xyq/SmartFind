"""
SmartFind 全局配置
--------------------
所有路径与魔法数集中在此，其他模块不再硬编码 "data/xxx" 或 ROOT/"web"/"test_images"。
这样无论从哪个目录启动 streamlit，路径都指向同一处。
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- 根目录
ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 数据目录
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"       # 监控图库（唯一一份，管理员上传也进这里）
UPLOAD_DIR = DATA_DIR / "uploads"     # 用户登记物品时上传的照片
CROP_DIR = DATA_DIR / "crops"         # YOLO 切片输出（调试用）
DB_PATH = DATA_DIR / "smartfind.db"   # SQLite 单文件数据库

# ---------------------------------------------------------------- 模型权重
MODELS_DIR = ROOT / "models"
YOLO_WEIGHTS = MODELS_DIR / "yolov8n.pt"
CLIP_MODEL_NAME = "ViT-B/32"

# ---------------------------------------------------------------- 算法默认参数
YOLO_CONF = 0.15          # YOLO 置信度阈值（监控场景宁可多框）
YOLO_MIN_SIZE = 32        # 最小候选框边长（像素）
<<<<<<< HEAD
CLIP_THRESHOLD = 0.29     # CLIP 余弦相似度判定阈值（第3步评测校准值）
=======
CLIP_THRESHOLD = 0.25     # CLIP 余弦相似度判定阈值
>>>>>>> origin/main
DEFAULT_TOP_K = 8         # 检索默认返回条数

# ---------------------------------------------------------------- 界面
ASSETS_DIR = ROOT / "app" / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
GRID_SLOTS = 8                        # 结果九宫格槽位

# ---------------------------------------------------------------- 管理员邀请码
# 注意：原实现把邀请码写死在源码里，公开仓库等于人人可注册管理员。
# 现改为优先读环境变量 SMARTFIND_ADMIN_CODE；未设置时退回原值，保证行为不变。
ADMIN_INVITE_CODE = os.environ.get("SMARTFIND_ADMIN_CODE", "smartfind2026")

# ---------------------------------------------------------------- 启动时确保目录存在
for _d in (DATA_DIR, IMAGE_DIR, UPLOAD_DIR, CROP_DIR):
    _d.mkdir(parents=True, exist_ok=True)
