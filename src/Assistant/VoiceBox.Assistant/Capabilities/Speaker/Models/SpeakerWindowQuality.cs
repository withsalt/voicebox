namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>单窗音频质量统计，用于决定该窗口是否具备送入声纹编码器的资格。</summary>
internal readonly record struct SpeakerWindowQuality(
    bool AllFinite,
    double Rms,
    double Peak,
    double ClippingRatio,
    double DcOffset,
    double SpeechRatio,
    int SpeechSamples,
    int SampleCount)
{
    public static SpeakerWindowQuality Invalid => new(false, 0, 0, 0, 0, 0, 0, 0);
}