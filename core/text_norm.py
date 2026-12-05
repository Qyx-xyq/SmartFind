# -*- coding: utf-8 -*-
<<<<<<< HEAD
"""兼容转发壳 —— 真正实现已合并到根目录 CLIP.py。

为不改动已定稿的网页（app/pages/search.py 只认 core.text_norm），
本文件保留下来，仅把符号从 CLIP.py 转发出去。词典/Query 改动请编辑 CLIP.py。
"""
from CLIP import (  # noqa: F401
    ZH2EN, EXPANSION, TEMPLATES, COLOR_ZH2EN, SUPPORTED_CLASSES,
    BACKGROUND_ANCHORS, translate_zh2en, normalize_query,
    expanded_prompts, format_prompt,
)
=======
"""
prompt_builder.py —— 中文失物描述 → 英文 CLIP prompt
====================================================================
原先是 CLIP.py 里的一段私有方法 + 一个内嵌词典，抽出来单独维护。

设计目标
    ① 对齐训练分布：只用 CLIP 预训练语料中常见的短句式，不自造"监控腔"。
       预训练图文对多是 "a photo of a red backpack" 这类简短名词短语，
       写成 "a surveillance camera view of ... in a room" 属于分布外句式，
       文本向量会偏离，反而降低匹配度。
    ② 规避歧义：mouse / keyboard / tablet / watch 这类多义词一律加限定词，
       改成 computer mouse / computer keyboard / tablet computer / wristwatch；
       "笔记本" 同时给出 paper notebook 与 laptop 两个候选。
    ③ 增加泛化：一个中文词对应多个英文候选，对外提供多条 prompt，
       由调用方编码后取最大值（max-pooling），单一译法失误时仍能命中。

对外接口
    format_text(text) -> str            兼容旧调用，返回单条最优 prompt
    build_prompts(text) -> list[str]    多条 prompt，供 max-pooling 提分
    parse_query(text) -> dict           解析详情，便于调试与界面提示
    is_recognized(text) -> bool         词典是否命中
    ZH2EN                               中文 → 英文主词，兼容旧引用

接入方式（不必改动本文件之外的任何逻辑，只需两行）
    from prompt_builder import build_prompts
    prompts = build_prompts(text) or [text]        # 空列表时退回原文，避免空 prompt
"""

from __future__ import annotations

import re
from functools import lru_cache

__all__ = [
    "ZH2EN", "format_text", "build_prompts", "parse_query",
    "is_recognized", "MAX_PROMPTS", "ENABLE_ONLINE_TRANSLATE",
]

# 断网环境可置 False，词典命中即足够，主流程不受影响
ENABLE_ONLINE_TRANSLATE = True
MAX_PROMPTS = 8

# 属性类别，决定英文修饰语顺序：颜色 → 材质 → 图案 → 主体
COLOR, MATERIAL, PATTERN, NOUN = "color", "material", "pattern", "noun"

# 场景类名词：只在没有失物类名词时才采用，避免"背包旁边有个人"被识别成 person
_SCENE_NOUNS = {
    "person", "man", "woman", "child", "elderly person", "student", "teacher",
    "police officer", "security guard", "cat", "dog", "rabbit", "bird", "fish",
    "turtle", "hamster", "bus", "car", "taxi", "bicycle", "electric scooter",
    "motorcycle", "subway", "train", "high-speed train", "airplane",
    "tricycle", "scooter", "hoverboard",
}

# 复数形态名词，前面不加 a/an
_PLURAL = {
    "keys", "headphones", "earphones", "wireless earbuds", "wired earphones",
    "glasses", "sunglasses", "contact lenses", "sneakers", "canvas shoes",
    "slippers", "socks", "gloves", "scissors", "clothes", "pants", "pajamas",
    "binoculars", "building blocks", "sports shoes",
}

_LEXICON: dict[str, tuple[str, tuple[str, ...]]] = {}
_ZH2EN_PRIMARY: dict[str, str] = {}


def _add(kind: str, table: dict[str, object]) -> None:
    for zh, en in table.items():
        seq = tuple(en) if isinstance(en, (tuple, list)) else (str(en),)
        _LEXICON[zh] = (kind, seq)
        _ZH2EN_PRIMARY[zh] = seq[0]


# ==================== 箱包 ====================
_add(NOUN, {
    "背包": "backpack", "书包": ("backpack", "school bag"), "双肩包": "backpack",
    "挎包": "shoulder bag", "单肩包": "shoulder bag", "手提包": "handbag",
    "手拎包": "handbag", "公文包": "briefcase", "腰包": "waist bag",
    "收纳包": "pouch", "化妆包": "makeup bag", "旅行包": ("travel bag", "duffel bag"),
    "行李箱": "suitcase", "拉杆箱": "suitcase", "旅行箱": "suitcase",
    "箱子": ("suitcase", "box"), "钱包": "wallet", "钱夹": "wallet",
    "卡包": "card holder", "笔袋": "pencil case", "文具盒": "pencil case",
    "购物袋": "shopping bag", "纸袋": "paper bag", "布袋": ("cloth bag", "tote bag"),
    "电脑包": "laptop bag", "相机包": "camera bag", "包": "bag", "袋子": "bag",
})

# ==================== 电子数码 ====================
_add(NOUN, {
    "手机": ("cell phone", "mobile phone"), "电话": "cell phone",
    "苹果手机": ("smartphone", "iphone"), "华为手机": ("smartphone", "android phone"),
    "平板": ("tablet computer", "tablet"),          # 规避"药片"歧义
    "笔记本电脑": "laptop",
    "笔记本": ("paper notebook", "laptop"),          # 两种含义都保留
    "电脑": "computer",
    "耳机": ("earphones", "headphones"),
    "蓝牙耳机": ("wireless earbuds", "bluetooth earphones"),
    "有线耳机": "wired earphones",
    "充电宝": "power bank", "充电器": "charger", "充电头": "charger",
    "数据线": "charging cable", "充电线": "charging cable",
    "鼠标": "computer mouse",                        # 规避"老鼠"歧义
    "键盘": "computer keyboard",                     # 规避"乐器"歧义
    "U盘": "usb flash drive", "优盘": "usb flash drive",
    "移动硬盘": "external hard drive", "硬盘": "hard drive",
    "相机": "camera", "单反": "dslr camera", "摄像机": "video camera",
    "手表": ("wristwatch", "watch"),                 # 规避动词"观看"
    "智能手表": "smart watch", "手环": "fitness band",
    "游戏机": "game console", "对讲机": "walkie talkie",
    "录音笔": "voice recorder", "计算器": "calculator",
    "手机壳": "phone case", "保护壳": "protective case",
    "钢化膜": "screen protector", "自拍杆": "selfie stick",
    "三脚架": "tripod", "麦克风": "microphone", "音箱": "speaker", "音响": "speaker",
    "投影仪": "projector", "路由器": "router", "电池": "battery",
    "灯泡": "light bulb", "手电筒": "flashlight", "手电": "flashlight",
    "台灯": "desk lamp", "风扇": "fan", "吹风机": "hair dryer",
    "电动牙刷": "electric toothbrush", "剃须刀": "razor",
})

# ==================== 服饰穿戴 ====================
_add(NOUN, {
    "帽子": "hat", "鸭舌帽": "cap", "棒球帽": "baseball cap", "毛线帽": "beanie",
    "围巾": "scarf", "手套": "gloves", "口罩": "face mask",
    "眼镜": "glasses", "墨镜": "sunglasses", "太阳镜": "sunglasses",
    "隐形眼镜": "contact lenses", "衣服": "clothes", "外套": "jacket",
    "夹克": "jacket", "卫衣": "hoodie", "毛衣": "sweater", "衬衫": "shirt",
    "裤子": "pants", "裙子": "skirt", "鞋子": "shoes", "运动鞋": "sneakers",
    "帆布鞋": "canvas shoes", "拖鞋": "slippers", "袜子": "socks",
    "领带": "tie", "皮带": "belt", "腰带": "belt", "睡衣": "pajamas",
    "泳衣": "swimsuit", "雨衣": "raincoat", "校服": "school uniform",
})

# ==================== 文具书籍 ====================
_add(NOUN, {
    "笔": "pen", "钢笔": "fountain pen", "圆珠笔": "ballpoint pen",
    "铅笔": "pencil", "中性笔": "gel pen", "马克笔": "marker",
    "荧光笔": "highlighter", "毛笔": "brush pen",
    "书": "book", "课本": "textbook", "字典": "dictionary", "词典": "dictionary",
    "尺子": "ruler", "橡皮": "eraser", "胶带": "tape", "订书机": "stapler",
    "剪刀": "scissors", "文件夹": "folder", "文件袋": "file bag",
    "画板": "drawing board", "画笔": "paint brush", "颜料": "paint",
    "作业本": "exercise book",                       # 避免 notebook 二义
})

# ==================== 杯瓶容器 ====================
_add(NOUN, {
    "水杯": ("cup", "water bottle"), "杯子": ("cup", "mug"),
    "保温杯": ("thermos cup", "thermos"), "水壶": "water bottle",
    "保温瓶": ("thermos", "vacuum flask"), "瓶子": "bottle", "瓶": "bottle",
    "矿泉水瓶": ("water bottle", "plastic bottle"),
    "茶杯": "teacup", "马克杯": "mug",
    "饭盒": "lunch box", "便当盒": "lunch box",
})

# ==================== 钥匙证件卡 ====================
_add(NOUN, {
    "钥匙": "keys", "钥匙扣": "keychain", "门禁卡": "access card",
    "公交卡": "bus card", "地铁卡": "metro card", "饭卡": "meal card",
    "校园卡": "campus card", "银行卡": "bank card", "身份证": "id card",
    "驾驶证": "driver license", "会员卡": "membership card", "卡片": "card",
})

# ==================== 雨具户外 ====================
_add(NOUN, {
    "伞": "umbrella", "雨伞": "umbrella", "遮阳伞": ("parasol", "sun umbrella"),
    "帐篷": "tent", "睡袋": "sleeping bag", "登山杖": "hiking pole",
    "望远镜": "binoculars", "指南针": "compass", "打火机": "lighter",
})

# ==================== 人物动物交通工具（场景类） ====================
_add(NOUN, {
    "人": "person", "男人": "man", "女人": "woman", "小孩": "child",
    "儿童": "child", "老人": "elderly person", "学生": "student",
    "老师": "teacher", "警察": "police officer", "保安": "security guard",
    "猫": "cat", "小猫": "cat", "狗": "dog", "小狗": "dog", "兔子": "rabbit",
    "鸟": "bird", "鱼": "fish", "乌龟": "turtle", "仓鼠": "hamster",
    "公交车": "bus", "巴士": "bus", "汽车": "car", "轿车": "car", "出租车": "taxi",
    "自行车": "bicycle", "电动车": "electric scooter", "摩托车": "motorcycle",
    "地铁": "subway", "火车": "train", "高铁": "high-speed train",
    "飞机": "airplane", "三轮车": "tricycle", "滑板车": "scooter",
    "平衡车": "hoverboard",
})

# ==================== 运动娱乐及其他 ====================
_add(NOUN, {
    "篮球": "basketball", "足球": "soccer ball", "排球": "volleyball",
    "羽毛球": ("badminton racket", "shuttlecock"),
    "乒乓球": "ping pong paddle", "网球": "tennis racket",
    "玩具": "toy", "娃娃": "doll", "玩偶": ("stuffed toy", "doll"),
    "积木": "building blocks", "拼图": "jigsaw puzzle", "瑜伽垫": "yoga mat",
    "跳绳": "jump rope", "哑铃": "dumbbell", "镜子": "mirror", "梳子": "comb",
    "指甲刀": "nail clipper", "药": "medicine", "药瓶": "medicine bottle",
    "纸巾": "tissue", "快递": ("package", "parcel"), "包裹": ("package", "parcel"),
    "行李": "luggage", "纸箱": "cardboard box", "盒子": "box",
})

# ==================== 颜色 ====================
_add(COLOR, {
    "紫色": "purple", "白色": "white", "黑色": "black", "红色": "red",
    "蓝色": "blue", "绿色": "green", "黄色": "yellow", "粉色": "pink",
    "灰色": "gray", "灰色系": "gray", "橙色": "orange", "棕色": "brown",
    "咖啡色": "brown", "银色": "silver", "金色": "gold", "透明": "transparent",
    "藏青色": "navy blue", "米色": "beige", "卡其色": "khaki",
})

# ==================== 材质与图案 ====================
_add(MATERIAL, {
    "皮革": "leather", "真皮": "leather", "帆布": "canvas", "尼龙": "nylon",
    "塑料": "plastic", "金属": "metal", "木质": "wooden", "玻璃": "glass",
    "棉": "cotton",
})
_add(PATTERN, {
    "条纹": "striped", "格子": "plaid", "卡通": "cartoon", "印花": "floral",
})

# 兼容旧引用：中文 → 主译名
ZH2EN = dict(_ZH2EN_PRIMARY)

# 预排序：贪心扫描时按"尽可能长的词"匹配，避免"双肩包"被"包"截断
_MAX_KEY_LEN = max(len(k) for k in _LEXICON)

_CJK = re.compile(r"[\u4e00-\u9fa5]")
_NOISE_PUNCT = re.compile(r"[，。、；：！？,.;:!?\"'“”‘’()（）\[\]【】]+")
_SPACES = re.compile(r"\s+")
_LATIN_KEEP = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,15}")
_LEAD_ARTICLE = re.compile(r"^(a|an|the)\s+", re.I)


def _has_chinese(s: str) -> bool:
    return bool(_CJK.search(s))


def _clean(s: str) -> str:
    s = _NOISE_PUNCT.sub(" ", str(s or "")).lower()
    return _SPACES.sub(" ", s).strip()


@lru_cache(maxsize=1024)
def _scan(text: str) -> tuple[tuple[tuple[str, str, tuple[str, ...]], ...], str]:
    """从左到右做最长匹配，返回 (命中项列表, 未命中的残余文本)。"""
    hits: list[tuple[str, str, tuple[str, ...]]] = []
    rest: list[str] = []
    i, n = 0, len(text)
    while i < n:
        for size in range(min(_MAX_KEY_LEN, n - i), 0, -1):
            frag = text[i:i + size]
            entry = _LEXICON.get(frag)
            if entry:
                kind, ens = entry
                if not hits or hits[-1][0] != frag:          # 相邻重复只记一次
                    hits.append((frag, kind, ens))
                i += size
                break
        else:
            rest.append(text[i])
            i += 1
    return tuple(hits), "".join(rest)


def parse_query(text: str) -> dict:
    """
    解析一条中文描述，返回可直接用于调试/展示的结构。

    返回字段
        ok          bool         是否成功构造出名词短语
        prompt      str          首选 prompt（未识别时为 ""）
        prompts     list[str]    全部候选 prompt
        noun        str          选中的主体名词
        noun_zh     str          主体名词对应的中文词
        color/material/pattern   str   命中的修饰词（英文）
        extras      list[str]    从原文中保留下来的拉丁字母片段（如品牌名）
        dropped     list[str]    被丢弃的残余中文（用于排查误杀）
    """
    text = _clean(text)
    if not text:
        return {"ok": False, "prompt": "", "prompts": [], "noun": "", "noun_zh": "",
                "color": "", "material": "", "pattern": "", "extras": [], "dropped": []}

    hits, rest = _scan(text)

    color = next((h[2][0] for h in hits if h[1] == COLOR), "")
    material = next((h[2][0] for h in hits if h[1] == MATERIAL), "")
    pattern = next((h[2][0] for h in hits if h[1] == PATTERN), "")

    nouns = [h for h in hits if h[1] == NOUN]
    # 优先取失物类名词，其次才退回场景类（人物/动物/交通工具）
    primary_nouns = [h for h in nouns if h[2][0] not in _SCENE_NOUNS] or nouns

    extras = _LATIN_KEEP.findall(rest)
    dropped = re.findall(r"[\u4e00-\u9fa5]{2,}", rest)

    if not primary_nouns:
        return {"ok": False, "prompt": "", "prompts": [], "noun": "", "noun_zh": "",
                "color": color, "material": material, "pattern": pattern,
                "extras": extras, "dropped": dropped}

    noun_zh, _, noun_ens = primary_nouns[0]
    prompts = _compose(noun_ens, color, material, pattern, extras)
    return {
        "ok": bool(prompts),
        "prompt": prompts[0] if prompts else "",
        "prompts": prompts,
        "noun": noun_ens[0],
        "noun_zh": noun_zh,
        "color": color,
        "material": material,
        "pattern": pattern,
        "extras": extras,
        "dropped": dropped,
    }


def _noun_phrase(noun: str, color: str, material: str, pattern: str,
                 extras: list[str]) -> str:
    """按英文形容词顺序拼装名词短语：颜色 → 材质 → 图案 → 品牌 → 主体。"""
    parts = [p for p in (color, material, pattern, *extras, noun) if p]
    return " ".join(parts)


_VOWEL_EXCEPT = ("usb", "uni", "eu", "one", "use")


def _with_article(np: str, noun: str) -> str:
    """给名词短语加冠词。复数名词不加；冠词由短语首词决定（a red umbrella）。"""
    if noun in _PLURAL:
        return np
    first = np.split(" ")[0].lower()
    art = "a" if first.startswith(_VOWEL_EXCEPT) else ("an" if first[0] in "aeiou" else "a")
    return f"{art} {np}"


def _compose(noun_ens: tuple[str, ...], color: str, material: str,
             pattern: str, extras: list[str]) -> list[str]:
    """
    生成多条 prompt。首条为主译名 + 最标准句式，其后按候选译名与句式降级。
    调用方把这些文本分别编码、逐图取最大相似度，即可获得跨译法的鲁棒性。
    """
    out: list[str] = []
    seen: set[str] = set()

    def push(s: str) -> None:
        s = _SPACES.sub(" ", s).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    for noun in noun_ens:
        np_ = _noun_phrase(noun, color, material, pattern, extras)
        push(f"a photo of {_with_article(np_, noun)}")

    main = noun_ens[0]
    np_main = _noun_phrase(main, color, material, pattern, extras)
    art_main = _with_article(np_main, main)
    push(art_main)                                  # 自然句式：a red backpack
    push(np_main)                                   # 裸名词短语，作为兜底句式

    return out[:MAX_PROMPTS]


def build_prompts(text: str) -> list[str]:
    """对外主接口：返回多条候选 prompt，供调用方取最大值。未识别时返回 []。"""
    return parse_query(text)["prompts"]


def is_recognized(text: str) -> bool:
    return parse_query(text)["ok"]


def format_text(text_query: str) -> str:
    """
    兼容旧调用的单条接口。
    返回 "" 表示词典与翻译都没能给出可用描述，调用方应提示用户换个说法，
    不要把空串直接送去 tokenize（否则会得到一条几乎无语义的文本向量）。
    """
    text = _clean(text_query)
    if not text:
        return ""

    # 纯英文输入：已是 CLIP 熟悉的句式则原样返回，否则补成标准句式
    if not _has_chinese(text):
        if any(k in text for k in ("photo", "picture", "view")):
            return text
        text = _LEAD_ARTICLE.sub("", text)          # 去掉自带的 a/an/the，避免叠词
        return "a photo of " + _with_article(text, text.split(" ")[-1])

    prompts = build_prompts(text)
    if prompts:
        return prompts[0]

    translated = _translate(text)
    if translated:
        np_ = _LEAD_ARTICLE.sub("", translated)
        return f"a photo of {_with_article(np_, np_.split(' ')[-1])}"
    return ""


def _translate(text: str) -> str:
    """词典未命中时的兜底翻译；未安装依赖或断网时静默返回空串。"""
    if not ENABLE_ONLINE_TRANSLATE:
        return ""
    try:
        from deep_translator import GoogleTranslator
    except Exception:
        return ""
    try:
        raw = GoogleTranslator(source="auto", target="en").translate(text) or ""
    except Exception:
        return ""
    raw = _clean(raw)
    raw = _LEAD_ARTICLE.sub("", raw)
    words = raw.split(" ")[:12]                    # 长句会稀释文本向量，截断
    return " ".join(words)


if __name__ == "__main__":
    cases = [
        "红色双肩包",
        "我丢了一个黑色的保温杯在食堂二楼",
        "笔记本电脑",
        "笔记本",
        "灰色笔记本电脑",
        "Nike 的黑色双肩包",
        "在椅子上有个蓝色的书包和一个穿黑衣服的人",
        "红色的雨伞",
        "钥匙",
        "鼠标",
        "",
    ]
    for q in cases:
        info = parse_query(q)
        print(f"{q!r:<40} ok={info['ok']}  noun={info['noun']!r:<18} "
              f"prompts={info['prompts'][:2]}")
>>>>>>> origin/main
