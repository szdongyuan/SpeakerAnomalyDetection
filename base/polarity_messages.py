"""User-facing polarity result descriptions."""


POLARITY_ITEM_LABEL = "极性检测 (POL) "
STATUS_LABELS = {
    "same": "同极性",
    "inverted": "反极性",
    "indeterminate": "无法判定",
}
REASON_LABELS = {
    "invalid_parameters": "极性检测参数无效",
    "invalid_sample_rate": "采样率无效",
    "invalid_audio": "录音包含无效数据",
    "length_mismatch": "录音与黄金波形长度不一致",
    "insufficient_samples": "有效录音长度不足",
    "clipping": "录音存在削波",
    "low_level": "录音电平过低",
    "narrowband_reference": "黄金波形频带过窄，无法可靠检测极性",
    "low_correlation": "与黄金波形的相关度不足",
    "delay_at_boundary": "延迟达到搜索边界，请检查工装或调整范围",
    "delay_out_of_range": "更强匹配位于允许延迟范围外，请检查工装或调整范围",
    "ambiguous_delay": "存在多个相近相关峰，延迟定位不明确",
    "invalid_reference": "黄金样本未包含已确认正接的极性参考",
    "reference_mismatch": "黄金样本采样率或采集通道不匹配",
    "stimulus_mismatch": "激励已变化，请重新录制黄金样本",
    "reference_changed": "黄金录音已变化，请重新录制黄金样本",
    "unsupported_mode": "极性检测仅支持播放并录制模式",
    "unsupported_stimulus": "极性检测支持扫频及多频段步进激励，不支持噪声激励",
    "missing_reference": "请先录制并保存极性黄金样本",
    "reference_error": "无法读取极性黄金样本，请检查文件",
}


def reason_text(reason):
    return REASON_LABELS.get(str(reason), REASON_LABELS["reference_error"])
