# SmartFind 训练组任务 SOP

> 面向：负责训练的两名组员
> 组长负责的部分：`app/`（界面）、`core/`（推理）、`data_access/`（数据库）—— **不要改这三个目录**
> 训练相关只动 `scripts/`、`data/`、`docs/`，避免和组长冲突

---

## 0. 先看清三个硬约束（决定怎么做，不看会走错方向）

### 约束 1：本机没有 GPU

```
torch: 2.14.0+cpu
CUDA 可用: False
CPU 核心数: 16
```

**影响**：
- `scripts/train_yolo.py` 里写的 `device=0` 会直接报错，CPU 环境必须改成 `device='cpu'`
- 不要按 YOLO 官方教程的 `epochs=100, imgsz=640` 跑，CPU 上要跑几小时
- 好消息：CLIP 那条线（小模型 + 合成数据集）在 CPU 上几分钟就能出结果

### 约束 2：自建图库只有 25~35 张，数量级不够做 YOLO 微调

YOLO 微调的经验下限是每类几百个实例。**用 25 张图微调 YOLOv8，唯一的结果是把预训练权重训坏**（严重过拟合，mAP 反而下降）。

**所以本项目的 YOLO 策略是：不微调，直接用 COCO 预训练权重推理。** 需求文档性能目标写的是"召回率达到较高水平"，不是"要微调"，用预训练权重 + 调低置信度阈值就能达标。

### 约束 3：课程要求"从零复现 CLIP"，这是硬交付物

需求文档 §9(2)(3) 明确要求：
- 从零复现的 CLIP 基础模型（基于合成数据集验证）
- 训练曲线、相似度矩阵、嵌入空间 t-SNE 可视化
- "纯 CLIP 直搜大图" vs "YOLO+CLIP 级联" 的准确率/召回率对比

**这三项现在一个都没有**（`scripts/train_clip.py` 不存在）。这是答辩的分数所在，也是本 SOP 的重点。

---

## 1. 环境准备（两人都做，10 分钟）

```bash
# 进入项目根目录
cd 你的路径/SmartFind

# 方式 A：已有 conda 环境（组长的机器上是这个）
conda activate SmartFind
python -V        # 应为 3.10.x

# 方式 B：没有这个环境，自己建一个
conda create -n SmartFind python=3.10 -y
conda activate SmartFind
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/openai/CLIP.git
```

**验收**：下面命令不报错即为环境就绪

```bash
python -c "import torch, clip, ultralytics, streamlit; print('env ok')"
```

---

## 2. 共同第一步：把拍好的照片放进项目（组长已拍完）

照片现在还在手机/下载目录里，**没有进项目**。体检脚本仍显示 14 张旧图。

```bash
# 把照片拷到 data/images/ 下
# Windows 示例（改成你的实际路径）：
cp /d/手机导出/*.jpg data/images/
```

**命名规范**（重要，后面标注和评测都要靠它）：

```
bk_black_01.jpg      背包-黑色-第1张
bk_red_01.jpg        背包-红色-第1张
cup_thermos_01.jpg   保温杯-第1张
cup_bottle_01.jpg    矿泉水瓶-第1张
umb_01.jpg           雨伞-第1张
phone_01.jpg         手机-第1张
keys_01.jpg          钥匙/校园卡-第1张
neg_desk_01.jpg      负样本：空桌子第1张
```

前缀含义：`bk`背包 / `cup`杯瓶 / `umb`雨伞 / `phone`手机 / `keys`钥匙卡 / `neg`负样本

**验收**：跑体检，第 [1] 栏图片数应 ≥ 25

```bash
python scripts/check_library.py
```

体检输出里 [4] 那一栏要尽量都变成 ✅。注意：**钥匙、校园卡不在 COCO 80 类里，YOLO 检不出是正常的，体检会显示"没有"——这不代表你没拍，标数据时人工补上即可。**

> 如果体检显示某类差几张，回去补拍那几张，别急着往下走。图库不达标，后面所有实验都没有意义。

---

## 3. 分工

| | 组员 A | 组员 B |
|---|---|---|
| 方向 | YOLO 侧 + 数据标注 | CLIP 从零复现 + 训练 |
| 核心产出 | 标注文件、数据集切分、YOLO 召回率报告 | 合成数据集、CLIP 训练脚本、三张可视化图 |
| 难度 | 中等（活多但不难） | 偏高（全项目最硬的一块） |
| 依赖 | 无 | 需要 A 的图库就位（不依赖标注） |

两条线可以并行：B 的工作只需要图片，不需要标注；A 的标注是给 YOLO 评估用的。

---

## 4. 组员 A：YOLO 侧 + 数据标注

### A1. 标注边界框（约 1 小时）

只标**失物类别**，不用标人、椅子、桌子这些背景物体。

**类别顺序必须固定**（写进后面的 `data.yaml`，顺序错了模型全乱）：

```
0: backpack      背包
1: handbag       手提包/单肩包
2: suitcase      行李箱
3: umbrella      雨伞
4: cup           水杯/保温杯
5: bottle        瓶子/矿泉水
6: cell phone    手机
7: keys          钥匙/校园卡
8: book          书本
```

**工具二选一**：

```bash
# 方案 A：labelImg（最轻，单人标注够用）
pip install labelImg
labelImg data/images data/classes.txt
# 左上角切换到 YOLO 格式（PascalVOC 和 YOLO 按钮互斥，选 YOLO）
# 快捷键：W 画框，D 下一张，A 上一张
```

```bash
# 方案 B：Label Studio（两人可协作，但要额外配导出）
pip install label-studio
label-studio start
```

先建 `data/classes.txt`，每行一个类名，顺序同上。

**标完检查**：
- `data/images/` 下每张图有对应的 `.txt`（YOLO 格式，每行 `类别 x_center y_center w h`，全是 0~1 的小数）
- 负样本图（`neg_*`）**可以是空 txt 文件**，但要存在——YOLO 靠空 txt 识别"这张图确实没有目标"

### A2. 切分数据集

⚠️ **这一步有坑，已经实测过**：`split_dataset.py` 要求 `images/` 和 `labels/` 是**两个分开的目录**，
而 labelImg 默认把 `.txt` 存在**图片同一个目录**里。如果直接把 `data/images/` 丢给它，
所有标签都会被当成"缺失"→ 生成一堆空 txt → 数据集等于全负样本。

正确顺序（已实测通过）：

```bash
cd data

# 1) 把 labelImg 产出的 txt 从 images/ 挪到独立的 labels/
mkdir -p labels
mv images/*.txt labels/ 2>/dev/null
ls images/*.jpg | wc -l    # 图片数
ls labels/*.txt | wc -l    # 标签数，应等于正样本图数量

# 2) 切分（脚本在当前目录找 images/ labels/，输出到 split_output/）
python ../scripts/split_dataset.py

cd ..
```

产出 `data/split_output/{train,val,test}/{images,labels}/`，默认 7:2:1。

**实测结果参考**（5 张图 / 4 个标签）：输出 train 3 / val 1 / test 1，
没有标签的图会生成 **0 字节空 txt**（这是正确的，YOLO 靠它识别"这张图确实没有目标"）。

**25 张图的现实问题**：7:2:1 切下来 test 只有 3 张，指标没有统计意义。
如果确实要训练，改 `scripts/split_dataset.py` 第 26 行：

```python
SPLIT_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}   # 25 张 -> 15/5/5
```

**如果决定不训练 YOLO（推荐，见约束 2），A2、A3 整段跳过，直接做 A4。**
A4 只需要标注文件，不需要切分。

### A3. 补数据集配置（仅当要训练时）

`data/data.yaml`（这个文件现在被归档了，是 0 字节空文件，需要重建）：

```yaml
path: ../data/split_output
train: train/images
val: val/images
test: test/images

nc: 9
names: ['backpack', 'handbag', 'suitcase', 'umbrella', 'cup', 'bottle', 'cell phone', 'keys', 'book']
```

然后改 `scripts/train_yolo.py` 三处：

```python
model.train(
    data="data/data.yaml",      # 改成实际路径
    epochs=30,                  # CPU 上 50 太久
    imgsz=512,                  # 640 → 512，CPU 提速约 1.5 倍
    batch=4,                    # 8 → 4，避免内存爆
    device='cpu',               # 关键：device=0 在无 GPU 机器上直接报错
    name="smartfind_custom",
)
```

### A4. 评估预训练 YOLO 的召回率（这是需求文档性能目标 1，必须做）

不训练也要测。写 `scripts/eval_yolo_recall.py`，逻辑：

1. 遍历 `data/images/` 的图，用预训练 `yolov8n.pt`（conf=0.15）检测
2. 读对应 `.txt` 标注（人工标的正样本框）
3. 对每个标注框，看是否有检测框与它 IoU ≥ 0.5
4. 计算召回率 = 命中数 / 标注框总数，输出表格

**验收输出**：一张 `docs/figures/yolo_recall.md` 表格，形如

| 类别 | 标注框数 | 命中数 | 召回率 |
|---|---|---|---|
| backpack | 6 | 5 | 83.3% |

### A5. 交付清单（组员 A）

- [ ] `data/images/` 下所有 `.txt` 标注文件
- [ ] `data/classes.txt`
- [ ] （若训练）`data/data.yaml` + 训练好的 `runs/detect/smartfind_custom/weights/best.pt`
- [ ] `scripts/eval_yolo_recall.py` + 召回率表格
- [ ] 一句话结论：预训练 YOLO 在这批监控图上召回率多少，哪类最差

---

## 5. 组员 B：CLIP 从零复现（核心任务）

目标不是"训出一个能用的模型"，而是**用最小的代价证明你理解了 CLIP 的对比学习机制**。答辩看的是训练曲线和可视化，不是精度。

### B1. 合成形状数据集（约 2 小时）

写 `scripts/make_synthetic.py`，程序化生成图片+描述，不需要找数据：

| 要素 | 取值 |
|---|---|
| 形状 | 圆 / 方 / 三角 |
| 颜色 | 红 / 绿 / 蓝 / 黄 |
| 位置 | 左上 / 中心 / 右下（可加随机偏移） |
| 背景 | 浅灰或白色 |
| 描述模板 | `"a red circle in the top left"` |

产出 2000~4000 张 64×64 或 96×96 的小图 + `annotations.csv`（`image_path, caption`）。

**关键**：caption 要包含"颜色+形状"两个变量，这样模型必须同时学会两者，相似度矩阵才有可解释的结构（同色不同形状、同形状不同色，各成一簇）。

**验收**：`data/synthetic/` 下有图 + csv，随机抽 3 张肉眼能看懂。

### B2. 从零实现 CLIP（约 1 天，本任务重点）

写 `scripts/train_clip.py`，结构：

```
图像编码器：torchvision.models.mobilenet_v3_small(pretrained=True) 取 features
            → 全局池化 → Linear(576, 256)
文本编码器：transformers.DistilBertModel("distilbert-base-uncased")
            → 取 [CLS] 向量 → Linear(768, 256)
两个向量各自 L2 归一化 → 温度参数 logit_scale（可学习的 nn.Parameter）

损失：对称 InfoNCE
     logits = logit_scale * image_emb @ text_emb.T     # (B, B)
     loss_i2t = CrossEntropy(logits, arange(B))
     loss_t2i = CrossEntropy(logits.T, arange(B))
     loss = (loss_i2t + loss_t2i) / 2
```

**必须自己写这段损失，不要直接调现成库** —— 课程学习目标是"理解 InfoNCE 原理"，答辩会问"为什么对角线是正样本"。

训练参数（CPU 友好）：
```python
batch_size = 32
epochs = 30
lr = 1e-4          # 主干也可以用 1e-5，投影层用 1e-3（可分组学习率）
max_text_len = 32
```

**注意**：两张编码器都设 `requires_grad = True`（全量微调）还是只训投影层，**建议都跑一遍做对比**——这本身就是一个小消融实验，能写进报告。

### B3. 出三张图（答辩直接要用）

| 图 | 怎么画 | 存到 |
|---|---|---|
| 训练 loss 曲线 | matplotlib，横轴 epoch 纵轴 loss | `docs/figures/loss_curve.png` |
| 相似度矩阵 | 8 张图 × 8 条文本的 cosine 热力图（imshow），对角线应最亮 | `docs/figures/similarity_matrix.png` |
| t-SNE 嵌入 | 取 200 张图的图像嵌入降维到 2D，按"形状"或"颜色"着色，同色/同形状应成簇 | `docs/figures/tsne.png` |

**验收标准**：相似度矩阵的对角线明显比非对角线亮；t-SNE 图能看出按颜色聚成 4 簇（或按形状 3 簇）。如果看不出来，说明没训起来，检查学习率和 loss 是否正常下降。

### B4.（选做，加分项）在监控图上微调投影层

利用 A 的标注（或自己肉眼标 20 张"背包/不是背包"），冻结两个主干，只训 `Linear(512, 512)` 投影层 + 对比损失。

这一项的收益：让投影层适配"监控俯视角"，是"微调/适配策略"（需求文档 §3.4.3(4)）的实际代码证据。

### B5. 交付清单（组员 B）

- [ ] `scripts/make_synthetic.py` + `data/synthetic/`
- [ ] `scripts/train_clip.py`（含手写 InfoNCE）
- [ ] `docs/figures/loss_curve.png`、`similarity_matrix.png`、`tsne.png`
- [ ] 训练日志（loss 从多少降到多少，贴数字）
- [ ] 一段 200 字的说明：预训练 CLIP 与从头训练的区别，你的模型在合成数据上学到了什么

---

## 6. 合并阶段：消融实验（两人一起，半天）

需求文档的"用数据证明级联架构的必要性"就靠这个。

组长已提供 `scripts/eval.py`，可以直接复用：

```bash
# 先填 data/eval_labels.csv 的 label 列（1=有该物品，0=没有）
# 然后跑四种文本策略对比
python scripts/eval.py --all
```

还要补两个对比（写进 `scripts/eval_ablation.py`）：

| 实验 | 做法 | 预期结论 |
|---|---|---|
| **纯 CLIP vs YOLO+CLIP** | `run_search(use_yolo=False)` 对比 `use_yolo=True` | 级联的 Top-1 更高、耗时更长，需给出取舍 |
| **Prompt 模板对比** | `"背包"` vs `"监控画面里的黑色背包"` | 加场景描述的模板通常更好，用数字说明 |

**输出一张总表**，格式：

| 方案 | Top-1 | Top-5 | 单图耗时 |
|---|---|---|---|
| 纯 CLIP 搜整图 | | | |
| YOLO + CLIP（现状模板） | | | |
| YOLO + CLIP（集成模板） | | | |
| YOLO + CLIP（对比 softmax） | | | |

---

## 7. 常见坑（踩过就别再踩）

| 现象 | 原因 | 解决 |
|---|---|---|
| `CUDA error` / `device=0` 报错 | 本机无 GPU | 改 `device='cpu'` |
| YOLO 训练 loss 不降 | 25 张图太少 | 别训了，用预训练权重 |
| 标注框全错位 | labelImg 存成了 PascalVOC 格式 | 切到 YOLO 格式重存 |
| `split_dataset.py` 找不到 images | 它在当前目录找 `images/` | 必须在 `data/` 下运行 |
| CLIP 训练 loss 一直在 4.1 附近不动 | logit_scale 初始化太大或 lr 太小 | 从 1e-4 起，`logit_scale` 用 `nn.Parameter(torch.tensor(2.659))` |
| 相似度矩阵全是一个色 | 模型退化了（所有输出趋同） | 检查是否忘了 L2 归一化 |
| 图库体检说"钥匙没有" | 钥匙不在 COCO 80 类 | 正常，人工标注即可 |

---

## 8. 一句话总结分工

- **组员 A**：把"图"变成"能评估的标注数据"，证明预训练 YOLO 够用（不需要训练）
- **组员 B**：从零写出 CLIP + InfoNCE，跑通并出图，证明你懂对比学习
- **组长**：负责界面/推理/数据库 + 评测框架 + 最后的合并与消融表

**最重要的提醒**：不要各自改 `app/`、`core/`、`data_access/` 下的文件。要动先跟组长说，否则合并时会大面积冲突。
