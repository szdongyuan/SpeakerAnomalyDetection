"""User-facing polarity result descriptions."""

from base.i18n import tr_

POLARITY_ITEM_LABEL = tr_("极性检测 (POL) ")
STATUS_LABELS = {
    "same": tr_("同极性"),
    "inverted": tr_("反极性"),
    "indeterminate": tr_("无法判定"),
}
REASON_LABELS = {
    "invalid_parameters": tr_("极性检测参数无效"),
    "invalid_sample_rate": tr_("采样率无效"),
    "invalid_audio": tr_("录音包含无效数据"),
    "length_mismatch": tr_("录音与黄金波形长度不一致"),
    "insufficient_samples": tr_("有效录音长度不足"),
    "clipping": tr_("录音存在削波"),
    "low_level": tr_("录音电平过低"),
    "narrowband_reference": tr_("黄金波形频带过窄，无法可靠检测极性"),
    "low_correlation": tr_("与黄金波形的相关度不足"),
    "delay_at_boundary": tr_("延迟达到搜索边界，请检查工装或调整范围"),
    "delay_out_of_range": tr_("更强匹配位于允许延迟范围外，请检查工装或调整范围"),
    "ambiguous_delay": tr_("存在多个相近相关峰，延迟定位不明确"),
    "invalid_reference": tr_("黄金样本未包含已确认正接的极性参考"),
    "reference_mismatch": tr_("黄金样本采样率或采集通道不匹配"),
    "stimulus_mismatch": tr_("激励已变化，请重新录制黄金样本"),
    "reference_changed": tr_("黄金录音已变化，请重新录制黄金样本"),
    "unsupported_mode": tr_("极性检测仅支持播放并录制模式"),
    "unsupported_stimulus": tr_("极性检测支持扫频及多频段步进激励，不支持噪声激励"),
    "missing_reference": tr_("请先录制并保存极性黄金样本"),
    "reference_error": tr_("无法读取极性黄金样本，请检查文件"),
}


def reason_text(reason):
    return REASON_LABELS.get(str(reason), REASON_LABELS["reference_error"])
