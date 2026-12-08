# -*- coding: utf-8 -*-
"""CLIP 算法总入口（图文匹配 + 中文词典/Query 归一化）
======================================================
本项目所有 CLIP 侧算法改动都集中在本文件，直接编辑这里即可。
（core/matcher.py、core/text_norm.py 现在只是转发到本文件的兼容壳，
  以免改动已定稿的网页 —— 网页只认 core.* 的导入路径。）

包含两代匹配器：
  * CLIPMatcher    —— 基础版（单模板直译，保留兼容接口）
  * EnhancedMatcher —— 项目主力（消融实验 mAP 0.256→0.530）：
      ① 同义词扩展 × 三模板平均嵌入
      ② 分批编码（64/批，防大图库撑爆 MPS 内存）
      ③ 阈值 0.29 校准 + 开放词汇背景锚定防误报

以及中文词典与 Prompt 构造：
  * ZH2EN / EXPANSION / TEMPLATES / 颜色×物品组合规范化 / expanded_prompts()
"""
import re

import torch
import clip

# 校准后的判定阈值（第3步：0.25→0.29，雨伞误报 37/45→17/45，F1 最优）
THRESHOLD = 0.29
# 开放词汇背景锚定边距：查询分数需比"空场景"锚点高出这么多
MARGIN = 0.04  # 校准值：真目标下限(红书包bk_red_02 boost分差0.043/笔袋0.063)与杂图上限(0.037)之间

# ============================================================================
# 一、中文词典与 Prompt 构造
# ============================================================================
# ================= 超级中英词典（原 CLIP.py 全量迁移） =================
ZH2EN = {
    # ---------- 箱包 ----------
    "背包": "backpack", "书包": "backpack", "双肩包": "backpack", "挎包": "shoulder bag",
    "单肩包": "shoulder bag", "手提包": "handbag", "手拎包": "handbag", "公文包": "briefcase",
    "腰包": "waist bag", "收纳包": "pouch", "化妆包": "makeup bag", "旅行包": "travel bag",
    "行李箱": "suitcase", "拉杆箱": "suitcase", "旅行箱": "suitcase", "箱子": "box",
    "钱包": "wallet", "钱夹": "wallet", "卡包": "card holder", "笔袋": "pencil case",
    "文具盒": "pencil case", "购物袋": "shopping bag", "纸袋": "paper bag", "布袋": "cloth bag",
    # ---------- 电子数码 ----------
    "手机": "mobile phone", "电话": "phone", "苹果手机": "iphone", "华为手机": "huawei phone",
    "平板": "tablet", "笔记本电脑": "laptop", "笔记本": "notebook", "电脑": "computer",
    "耳机": "earphones", "蓝牙耳机": "bluetooth earphones", "有线耳机": "wired earphones",
    "充电宝": "power bank", "充电器": "charger", "数据线": "cable", "充电线": "charging cable",
    "鼠标": "mouse", "键盘": "keyboard", "U盘": "usb drive", "优盘": "usb drive",
    "移动硬盘": "external hard drive", "硬盘": "hard drive", "相机": "camera",
    "单反": "dslr camera", "摄像机": "video camera", "手表": "watch", "智能手表": "smart watch",
    "手环": "fitness band", "游戏机": "game console", "对讲机": "walkie talkie",
    "录音笔": "voice recorder", "计算器": "calculator", "手机壳": "phone case",
    "保护壳": "protective case", "钢化膜": "screen protector", "自拍杆": "selfie stick",
    "三脚架": "tripod", "麦克风": "microphone", "音箱": "speaker", "音响": "speaker",
    "投影仪": "projector", "路由器": "router", "电池": "battery", "灯泡": "light bulb",
    "手电筒": "flashlight", "手电": "flashlight", "台灯": "desk lamp", "风扇": "fan",
    "吹风机": "hair dryer", "电动牙刷": "electric toothbrush", "剃须刀": "razor", "充电头": "charger",
    # ---------- 服饰穿戴 ----------
    "帽子": "hat", "鸭舌帽": "cap", "棒球帽": "baseball cap", "毛线帽": "beanie",
    "围巾": "scarf", "手套": "gloves", "口罩": "face mask", "眼镜": "glasses",
    "墨镜": "sunglasses", "太阳镜": "sunglasses", "隐形眼镜": "contact lenses",
    "衣服": "clothes", "外套": "jacket", "夹克": "jacket", "卫衣": "hoodie",
    "毛衣": "sweater", "衬衫": "shirt", "裤子": "pants", "裙子": "skirt",
    "鞋子": "shoes", "运动鞋": "sneakers", "帆布鞋": "canvas shoes", "拖鞋": "slippers",
    "袜子": "socks", "领带": "tie", "皮带": "belt", "腰带": "belt",
    "睡衣": "pajamas", "泳衣": "swimsuit", "雨衣": "raincoat", "校服": "school uniform",
    # ---------- 文具书籍 ----------
    "笔": "pen", "钢笔": "fountain pen", "圆珠笔": "ballpoint pen", "铅笔": "pencil",
    "中性笔": "gel pen", "马克笔": "marker", "荧光笔": "highlighter", "毛笔": "brush pen",
    "书": "book", "课本": "textbook", "字典": "dictionary", "词典": "dictionary",
    "尺子": "ruler", "橡皮": "eraser", "胶带": "tape", "订书机": "stapler",
    "剪刀": "scissors", "文件夹": "folder", "文件袋": "file bag", "画板": "drawing board",
    "画笔": "paint brush", "颜料": "paint", "作业本": "notebook",
    # ---------- 杯瓶容器 ----------
    "水杯": "cup", "杯子": "cup", "保温杯": "thermos cup", "水壶": "water bottle",
    "保温瓶": "thermos", "瓶子": "bottle", "瓶": "bottle", "矿泉水瓶": "water bottle",
    "茶杯": "teacup", "马克杯": "mug", "饭盒": "lunch box", "便当盒": "lunch box",
    # ---------- 钥匙证件卡 ----------
    "钥匙": "keys", "钥匙扣": "keychain", "门禁卡": "access card", "公交卡": "bus card",
    "地铁卡": "metro card", "饭卡": "meal card", "校园卡": "campus card",
    "银行卡": "bank card", "身份证": "id card", "驾驶证": "driver license",
    "会员卡": "membership card", "卡片": "card",
    # ---------- 雨具户外 ----------
    "伞": "umbrella", "雨伞": "umbrella", "遮阳伞": "parasol", "帐篷": "tent",
    "睡袋": "sleeping bag", "登山杖": "hiking pole", "望远镜": "binoculars",
    "指南针": "compass", "打火机": "lighter",
    # ---------- 颜色 ----------
    "紫色": "purple", "白色": "white", "黑色": "black", "红色": "red",
    "蓝色": "blue", "绿色": "green", "黄色": "yellow", "粉色": "pink",
    "灰色": "gray", "橙色": "orange", "棕色": "brown", "咖啡色": "brown",
    "银色": "silver", "金色": "gold", "透明": "transparent", "藏青色": "navy blue",
    # ---------- 材质图案 ----------
    "皮革": "leather", "真皮": "leather", "帆布": "canvas", "尼龙": "nylon",
    "塑料": "plastic", "金属": "metal", "木质": "wooden", "玻璃": "glass",
    "条纹": "striped", "格子": "plaid", "卡通": "cartoon", "印花": "floral print",
    # ---------- 人物动物 ----------
    "人": "person", "男人": "man", "女人": "woman", "小孩": "child", "儿童": "child",
    "老人": "elderly person", "学生": "student", "老师": "teacher", "警察": "police officer",
    "保安": "security guard", "猫": "cat", "小猫": "cat", "狗": "dog", "小狗": "dog",
    "兔子": "rabbit", "鸟": "bird", "鱼": "fish", "乌龟": "turtle", "仓鼠": "hamster",
    # ---------- 交通工具 ----------
    "公交车": "bus", "巴士": "bus", "汽车": "car", "轿车": "car", "出租车": "taxi",
    "自行车": "bicycle", "电动车": "electric scooter", "摩托车": "motorcycle",
    "地铁": "subway", "火车": "train", "高铁": "high-speed train", "飞机": "airplane",
    "三轮车": "tricycle", "滑板车": "scooter", "平衡车": "hoverboard",
    # ---------- 运动娱乐 / 其他 ----------
    "篮球": "basketball", "足球": "soccer ball", "排球": "volleyball",
    "羽毛球": "badminton racket", "乒乓球": "ping pong paddle", "网球": "tennis racket",
    "玩具": "toy", "娃娃": "doll", "玩偶": "stuffed toy", "积木": "building blocks",
    "拼图": "puzzle", "瑜伽垫": "yoga mat", "跳绳": "jump rope", "哑铃": "dumbbell",
    "镜子": "mirror", "梳子": "comb", "指甲刀": "nail clipper", "药": "medicine",
    "药瓶": "medicine bottle", "纸巾": "tissue", "快递": "package", "包裹": "package",
    "行李": "luggage", "纸箱": "cardboard box", "盒子": "box", "袋子": "bag",
}

# ================= 同义词扩展表（消融验证有效） =================
EXPANSION = {
    "背包": ["backpack", "school backpack", "knapsack"],
    "双肩包": ["backpack", "knapsack", "rucksack"],
    "书包": ["backpack", "school backpack", "schoolbag"],
    "黑色背包": ["black backpack", "black school backpack"],
    "红色背包": ["red backpack", "red school backpack"],
    "水杯": ["cup", "paper cup", "plastic cup", "water bottle", "mug"],
    "保温杯": ["thermos cup", "insulated water bottle", "vacuum flask"],
    "手机": ["cell phone", "smartphone", "mobile phone"],
    "雨伞": ["umbrella", "folded umbrella"],
    "鼠标": ["computer mouse", "wireless mouse"],
    "键盘": ["keyboard", "computer keyboard"],
    "耳机": ["headphones", "earphones"],
    "U盘": ["usb flash drive", "usb stick"],
    "眼镜": ["eyeglasses", "a pair of glasses"],
    "帽子": ["hat", "cap"],
    "书": ["book", "textbook"],
    "笔袋": ["pencil case", "pencil pouch", "plush pencil pouch on a desk",
             "stationery pouch", "pen bag"],
}

# 三场景模板：原监控模板 + 教室桌面 + 近景（三模板平均嵌入，R@1 提升）
TEMPLATES = [
    "a surveillance camera view of a {} in a room",
    "a photo of a {}",
    "a close-up photo of a {}",
]

# 颜色中文→英文（颜色×物品组合查询用）
COLOR_ZH2EN = {"红色": "red", "黑色": "black", "蓝色": "blue", "绿色": "green",
               "黄色": "yellow", "粉色": "pink", "白色": "white", "紫色": "purple"}

# 已知支持类别：图库真实存在、阈值 0.29 已校准；其余开放词汇加背景锚定防误报
SUPPORTED_CLASSES = {"背包", "双肩包", "书包", "黑色背包", "红色背包",
                     "水杯", "保温杯", "手机", "雨伞"}

# 背景锚点：查询分数必须明显高于"空板凳/空桌面"才判找到（防形状巧合误报）
BACKGROUND_ANCHORS = [
    "an empty classroom chair with nothing on it",
    "a chair backrest with no objects",
    "an empty desk surface",
]


def translate_zh2en(text: str) -> str:
    """中文 → 英文（本地大词典，长词优先防止"双肩包"被"包"截断）。"""
    matched_en = []
    temp = str(text).strip()
    for zh in sorted(ZH2EN.keys(), key=len, reverse=True):
        if zh in temp:
            matched_en.append(ZH2EN[zh])
            temp = temp.replace(zh, " ")
    if matched_en:
        return " ".join(dict.fromkeys(matched_en))  # 去重保序
    return str(text).strip()


def normalize_query(query: str) -> str:
    """查询规范化：'红背包'→'红色背包'（词典整词匹配，省'色'会丢颜色信息）。"""
    return re.sub(r"([红黑蓝绿黄粉白紫])(?=背包|书包|水杯|手机|雨伞)", r"\1色", str(query).strip())


def expanded_prompts(query: str) -> list:
    """中文查询 → 英文 prompt 列表（统一入口）。
    优先级：精确同义词词条 > 颜色×物品组合 > 词典直译。"""
    query = normalize_query(query)
    syns = None
    if query in EXPANSION:
        syns = EXPANSION[query]
    else:
        # 颜色×物品组合："红色书包" = red + 基础物品全部同义词
        m = re.match(r"^(\S+?色)(包|双肩包|书包|水杯|保温杯|手机|雨伞)$", query)
        if m and m.group(1) in COLOR_ZH2EN:
            base = m.group(2)
            if base in EXPANSION:
                c = COLOR_ZH2EN[m.group(1)]
                syns = [f"{c} {s}" for s in EXPANSION[base]]
    if syns is None:
        en = translate_zh2en(query)
        syns = [en]
    return [tpl.format(s) for s in syns for tpl in TEMPLATES]


def format_prompt(text_query: str) -> str:
    """兼容旧接口：词典直译 + 监控场景包装（原 CLIPMatcher._format_text）。"""
    text = str(text_query).strip()
    if any('\u4e00' <= ch <= '\u9fa5' for ch in text):
        text = translate_zh2en(text)
    if "photo" not in text and "picture" not in text and "view" not in text:
        return f"a surveillance camera view of a {text} in a room"
    return text


# ============================================================================
# 二、CLIP 模型加载与匹配器
# ============================================================================
# ================= 全局模型单例 =================
_GLOBAL_MODEL = None
_GLOBAL_PREPROCESS = None
_GLOBAL_DEVICE = None


def load_clip_model(model_name="ViT-B/32"):
    global _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    if _GLOBAL_MODEL is not None:
        return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE
    _GLOBAL_DEVICE = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
    print(f"正在加载 CLIP 模型: {model_name} (设备: {_GLOBAL_DEVICE})...")
    _GLOBAL_MODEL, _GLOBAL_PREPROCESS = clip.load(model_name, device=_GLOBAL_DEVICE)
    print("CLIP 模型加载完成！")
    return _GLOBAL_MODEL, _GLOBAL_PREPROCESS, _GLOBAL_DEVICE


# ================= 基础匹配器（兼容接口） =================
class CLIPMatcher:
    def __init__(self, model_name="ViT-B/32", threshold=THRESHOLD):
        self.model, self.preprocess, self.device = load_clip_model(model_name)
        self.threshold = threshold

    def _format_text(self, text_query):
        return format_prompt(text_query)

    def match_images(self, text_query: str, candidate_images: list, top_k: int = 5):
        if not str(text_query or "").strip():
            return {"status": "error", "is_found": False, "message": "输入文本为空",
                    "best_score": 0.0, "top_k_results": []}
        if not candidate_images:
            return {"status": "error", "is_found": False, "message": "未收到候选子图",
                    "best_score": 0.0, "top_k_results": []}
        try:
            formatted = format_prompt(text_query)
            with torch.no_grad():
                tok = clip.tokenize([formatted]).to(self.device)
                tf = self.model.encode_text(tok)
                tf /= tf.norm(dim=-1, keepdim=True)
                batch = torch.stack([self.preprocess(im) for im in candidate_images]).to(self.device)
                feats = self.model.encode_image(batch).float()
                feats /= feats.norm(dim=-1, keepdim=True)
                scores = (tf.float() @ feats.T).squeeze(0).cpu().numpy().tolist()
            results = sorted(zip(candidate_images, scores), key=lambda x: -x[1])[:top_k]
            best = results[0][1] if results else 0.0
            return {"status": "success", "is_found": best >= self.threshold,
                    "best_score": round(best, 4), "top_k_results": results,
                    "message": "✅ 找到目标！" if best >= self.threshold
                    else "❌ 未找到目标（相似度未达到阈值）"}
        except Exception as e:
            return {"status": "error", "is_found": False,
                    "message": f"图像编码或匹配失败: {e}",
                    "best_score": 0.0, "top_k_results": []}


# ================= 增强匹配器（项目主力） =================
class EnhancedMatcher:
    """接口与 CLIPMatcher.match_images 兼容。"""

    def __init__(self, clip_model, preprocess, device, threshold=THRESHOLD):
        self.model = clip_model
        self.preprocess = preprocess
        self.device = device
        self.threshold = threshold

    @torch.no_grad()
    def encode_text(self, texts):
        """多 prompt 平均嵌入（同义词×模板融合），统一 float32 防 MPS fp16 崩溃。"""
        feats = [self.model.encode_text(clip.tokenize([t]).to(self.device))
                 for t in texts]
        f = torch.cat(feats).mean(0)
        return (f / f.norm()).float()

    @torch.no_grad()
    def encode_text_multi(self, texts):
        """每条 prompt 单独编码成一行（不做平均），供 max-pooling 使用。"""
        feats = [self.model.encode_text(clip.tokenize([t]).to(self.device))
                 for t in texts]
        m = torch.cat(feats).float()
        return m / m.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_images(self, images, batch_size=64):
        """分批编码（防大图库一次性进 MPS 撑爆内存），返回归一化特征。"""
        feats = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in
                                 images[i:i + batch_size]]).to(self.device)
            f = self.model.encode_image(batch).float()
            f /= f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu())
            del batch
        return torch.cat(feats)

    @torch.no_grad()
    def match_images(self, text_query, candidate_images, top_k=5):
        if not candidate_images:
            return {"status": "error", "is_found": False, "message": "未收到候选子图",
                    "best_score": 0.0, "top_k_results": []}
        prompts = expanded_prompts(text_query)
        tfs = self.encode_text_multi(prompts)
        feats = self.encode_images(candidate_images)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        # max-pooling：每条 prompt×模板单独打分取最大（设计文档原方案）。
        # 对比 mean-pooling：场景模板("on a desk"/"in a room")不再稀释物品信号，
        # 空桌椅蹭分、暗色物品掉分的问题一并解决。
        mat = (tfs.cpu() @ feats.T)
        if mat.dim() == 1:
            mat = mat.unsqueeze(1)
        scores = mat.max(dim=0).values.tolist()

        # 颜色一致性门控（A优化）：
        # - 排序用"只罚不奖" pen = s + min(0, s-c)：对照色证据只压低
        #   "更像对照色"的图，不给暗色场景加分（防黑查询命中数回归）
        # - 命中判定用"颜色证据增强分" boost = s + (s-c)：红书包这类
        #   颜色查询原始分过不了背景锚定边距，用增强分判定是否命中
        _COLOR_OPPOSITE = {"红色": "黑色", "黑色": "红色"}
        zh, en = None, None
        q = normalize_query(text_query)
        for _zh, _en in COLOR_ZH2EN.items():
            if _zh in q:
                zh, en = _zh, _en
                break
        boost = None
        if zh and zh in _COLOR_OPPOSITE:
            opp_en = COLOR_ZH2EN[_COLOR_OPPOSITE[zh]]
            c_prompts = [re.sub(r"\b" + re.escape(en) + r"\b", opp_en, p_, flags=re.I)
                         for p_ in prompts]
            cmat = (self.encode_text_multi(c_prompts).cpu() @ feats.T)
            if cmat.dim() == 1:
                cmat = cmat.unsqueeze(1)
            cscores = cmat.max(dim=0).values.tolist()
            boost = [s_ + (s_ - c_) for s_, c_ in zip(scores, cscores)]
            scores = [s_ + min(0.0, s_ - c_) for s_, c_ in zip(scores, cscores)]

        results = sorted(zip(candidate_images, scores), key=lambda x: -x[1])
        top_results = results[:top_k]
        best = top_results[0][1] if top_results else 0.0

        if text_query in SUPPORTED_CLASSES:
            # 已校准类别：阈值判定（第1-3步评测验证过）
            found = bool(best >= self.threshold)
        else:
            # 开放词汇：分数需同时过阈值且明显高于背景锚点，防"形状巧合"误报
            bg_mat = (self.encode_text_multi(BACKGROUND_ANCHORS).cpu() @ feats.T)
            if bg_mat.dim() == 1:
                bg_mat = bg_mat.unsqueeze(1)
            bg_scores = bg_mat.max(dim=0).values.tolist()
            # 逐裁片自比：每张裁片拿自己的查询分减自己的背景锚分。
            # 旧实现拿"最佳裁片的查询分"比"全场最差裁片的背景分"，
            # 同图里一把椅子就能稀释掉真目标的分差（笔袋误杀根因）。
            if boost is not None:
                found = bool(any(bb_ >= self.threshold and (bb_ - bg_) >= MARGIN
                                 for bb_, bg_ in zip(boost, bg_scores)))
            else:
                found = bool(any(sc_ >= self.threshold and (sc_ - bg_) >= MARGIN
                                 for sc_, bg_ in zip(scores, bg_scores)))
        return {"status": "success", "is_found": found,
                "best_score": round(best, 4), "top_k_results": top_results,
                "prompts": prompts,
                "message": ("✅ 找到目标！" if found
                            else "❌ 未找到目标（未超过背景锚点，图库中可能没有该物品）")}
