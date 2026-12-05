"""界面里各种选项的中文显示名（不改配置里保存的值）。"""

LANGUAGE_NAMES_ZH = {
    "自动检测": "自动检测",
    "英语": "英语",
    "中文": "中文",
    "日本語": "日语",
    "韩语": "韩语",
    "粤语": "粤语",
    "法语": "法语",
    "德语": "德语",
    "西班牙语": "西班牙语",
    "俄语": "俄语",
    "葡萄牙语": "葡萄牙语",
    "土耳其语": "土耳其语",
    "Polish": "波兰语",
    "Catalan": "加泰罗尼亚语",
    "Dutch": "荷兰语",
    "Arabic": "阿拉伯语",
    "Swedish": "瑞典语",
    "Italian": "意大利语",
    "Indonesian": "印尼语",
    "Hindi": "印地语",
    "Finnish": "芬兰语",
    "Vietnamese": "越南语",
    "Hebrew": "希伯来语",
    "Ukrainian": "乌克兰语",
    "Greek": "希腊语",
    "Malay": "马来语",
    "Czech": "捷克语",
    "Romanian": "罗马尼亚语",
    "Danish": "丹麦语",
    "Hungarian": "匈牙利语",
    "Tamil": "泰米尔语",
    "Norwegian": "挪威语",
    "Thai": "泰语",
    "Urdu": "乌尔都语",
    "Croatian": "克罗地亚语",
    "Bulgarian": "保加利亚语",
    "Lithuanian": "立陶宛语",
    "Latin": "拉丁语",
    "Maori": "毛利语",
    "Malayalam": "马拉雅拉姆语",
    "Welsh": "威尔士语",
    "Slovak": "斯洛伐克语",
    "Telugu": "泰卢固语",
    "Persian": "波斯语",
    "Latvian": "拉脱维亚语",
    "Bengali": "孟加拉语",
    "Serbian": "塞尔维亚语",
    "Azerbaijani": "阿塞拜疆语",
    "Slovenian": "斯洛文尼亚语",
    "Kannada": "卡纳达语",
    "Estonian": "爱沙尼亚语",
    "Macedonian": "马其顿语",
    "Breton": "布列塔尼语",
    "Basque": "巴斯克语",
    "Icelandic": "冰岛语",
    "Armenian": "亚美尼亚语",
    "Nepali": "尼泊尔语",
    "Mongolian": "蒙古语",
    "Bosnian": "波斯尼亚语",
    "Kazakh": "哈萨克语",
    "Albanian": "阿尔巴尼亚语",
    "Swahili": "斯瓦希里语",
    "Galician": "加利西亚语",
    "Marathi": "马拉地语",
    "Punjabi": "旁遮普语",
    "Sinhala": "僧伽罗语",
    "Khmer": "高棉语",
    "Shona": "绍纳语",
}

VAD_METHOD_NAMES_ZH = {
    "silero_v3": "Silero v3（兼容旧版）",
    "silero_v4": "Silero v4（推荐）",
    "silero_v5": "Silero v5（新版）",
    "silero_v4_fw": "Silero v4 FW（最准）",
    "pyannote_v3": "Pyannote v3（高精度）",
    "pyannote_onnx_v3": "Pyannote ONNX v3（轻量）",
    "webrtc": "WebRTC（快速）",
    "auditok": "Auditok（音频活动检测）",
}

DEVICE_NAMES_ZH = {
    "cuda": "GPU（CUDA）",
    "cpu": "CPU",
    "auto": "自动",
}

FASTER_WHISPER_MODEL_NAMES_ZH = {
    "tiny": "tiny（极小，最快）",
    "base": "base（基础）",
    "small": "small（小）",
    "medium": "medium（中等）",
    "large-v1": "large-v1（大）",
    "large-v2": "large-v2（大）",
    "large-v3": "large-v3（大，推荐）",
    "large-v3-turbo": "large-v3-turbo（大，快速）",
}

WHISPER_CPP_MODEL_NAMES_ZH = {
    "tiny": "tiny（极小）",
    "tiny.en": "tiny.en（英文极小）",
    "base": "base（基础）",
    "base.en": "base.en（英文基础）",
    "small": "small（小）",
    "small.en": "small.en（英文小）",
    "medium": "medium（中等）",
    "medium.en": "medium.en（英文中等）",
    "large-v1": "large-v1（大）",
    "large-v2": "large-v2（大）",
    "large-v3": "large-v3（大）",
}


_CHANNEL_NAMES_ZH = (
    "前左", "前右", "中置", "低频", "后左", "后右", "侧左", "侧右",
)


_CHANNEL_SHORT_NAMES = ("L", "R", "C", "LFE", "Ls", "Rs", "Lb", "Rb")


def short_audio_channel_name(index: int, total: int) -> str:
    """矩阵表头和摘要用的短声道名，例如 L / R / C / LFE / Ls。"""
    if total <= 1:
        return "M"
    if total == 2:
        return ("L", "R")[index] if 0 <= index < 2 else f"C{index + 1}"
    if 0 <= index < len(_CHANNEL_SHORT_NAMES):
        return _CHANNEL_SHORT_NAMES[index]
    return f"C{index + 1}"


def audio_channel_name(index: int, total: int) -> str:
    """音轨内单个声道的可读名称（index 从 0 开始）。"""
    if total <= 1:
        return "单声道"
    if total == 2:
        return ("左声道", "右声道")[index] if 0 <= index < 2 else f"第 {index + 1} 声道"
    if 0 <= index < len(_CHANNEL_NAMES_ZH):
        return f"{_CHANNEL_NAMES_ZH[index]}（第 {index + 1} 声道）"
    return f"第 {index + 1} 声道"


def zh_language(name: str) -> str:
    return LANGUAGE_NAMES_ZH.get(name, name)


def localize_combo(combo, mapping: dict) -> None:
    """按 itemData 的 value 替换下拉框显示文字，不改变保存值。"""
    for i in range(combo.count()):
        data = combo.itemData(i)
        key = getattr(data, "value", data)
        label = mapping.get(key)
        if label:
            combo.setItemText(i, label)
