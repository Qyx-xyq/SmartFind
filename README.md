# SmartFind —— 慧眼寻物

基于 **YOLO 候选区域检测 + CLIP 图文匹配** 的失物招领检索原型系统。
用户输入遗失物品的中文描述，系统在监控图库中定位候选区域并按语义相似度排序返回。

---

## 目录结构

```
SmartFind/
├── app/                      界面层（Streamlit）
│   ├── main.py               唯一入口：登录态判断 + 页面路由
│   ├── pages/
│   │   ├── auth.py           登录 / 注册
│   │   ├── search.py         智能检索（结果九宫格、历史记录）
│   │   ├── register_item.py  失物登记
│   │   └── admin.py          管理员后台（图片管理、用户名单）
│   └── assets/logo.png
│
├── core/                     算法层
│   ├── detector.py           YOLO：检测候选区域并裁剪
│   ├── matcher.py            CLIP：图文特征提取 + 余弦相似度
│   └── text_norm.py          中文描述 → 英文监控场景 prompt（含 250 词条词典）
│
├── data_access/              数据访问层
│   └── db_manager.py         SQLite 读写（users / lost_items）
│
├── models/                   只放模型权重
│   └── yolov8n.pt            YOLOv8 预训练权重（需自行下载，已 gitignore）
│
├── scripts/                  离线脚本（不参与系统运行时）
│   ├── eval.py               检索效果评测：Top-1/Top-5/MRR/AUC，四种文本策略对比
│   ├── check_library.py      图库体检：类别覆盖、正负样本数、重复与损坏检查
│   ├── batch_test.py         命令行批量推理，切片按分数存盘
│   ├── train_yolo.py         YOLO 微调（可选，本项目未启用）
│   └── split_dataset.py      数据集划分（可选，本项目未启用）
│
├── tests/
│   └── test_clip.py          CLIP 模块独立自检
│
├── data/
│   ├── images/               监控图库（唯一一份，管理员上传也进这里）
│   ├── uploads/              用户登记上传的照片
│   ├── crops/                YOLO 切片输出
│   └── smartfind.db          SQLite 数据库（首次运行自动建表）
│
├── config.py                 全部路径与阈值集中在此
├── requirements.txt
└── archive/                  归档的冗余文件（不参与运行）
```

---

## 快速开始

```bash
# 1. 装依赖（建议 Python 3.10 虚拟环境）
pip install -r requirements.txt

# 2. 放好权重：把 yolov8n.pt 放到 models/ 下
#    https://github.com/ultralytics/assets/releases

# 3. 把监控图片放进 data/images/

# 4. 启动（必须在项目根目录）
streamlit run app/main.py
```

首次运行会自动创建 `data/` 下的目录与 SQLite 表，并下载 CLIP 权重（`ViT-B/32`，约 350 MB，需联网，之后走本地缓存）。

---

## 关键说明

**管理员注册**：注册页的「管理员内部邀请码」默认值为 `smartfind2026`。
生产部署时请通过环境变量覆盖，不要用默认值：

```bash
# Windows PowerShell
$env:SMARTFIND_ADMIN_CODE="你的自定义邀请码"
# macOS / Linux
export SMARTFIND_ADMIN_CODE="你的自定义邀请码"
```

**路径约定**：所有路径常量集中在 `config.py`，其他文件一律 `from config import ...`，不再出现 `web/test_images` 之类的相对路径。

**模型权重不进仓库**：`models/yolov8n.pt` 与 CLIP 权重都很大，已在 `.gitignore` 中排除，请每人本地自行下载。

---

## 已知待办

- [ ] YOLO 只返回裁剪图，不返回边界框坐标 → 无法在原图上画候选框（需求 3.3「结果可视化」）
- [ ] 检索历史只存在 `st.session_state`，刷新即失，尚未落库
- [ ] 图库对所有登录用户共享，未做按用户的数据隔离（需求 2.4 安全性）
- [ ] 未实现「未找回物品暂存 + 监控更新后再匹配」（F04）
- [ ] 缺少 CLIP 图像特征缓存，每次查询都重算
- [ ] `scripts/train_clip.py` 尚未编写（需求 9 要求的自建双编码器 + 对比学习）
