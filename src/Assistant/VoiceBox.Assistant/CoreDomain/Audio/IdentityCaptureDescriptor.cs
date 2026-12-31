using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>
/// 声明式身份识别采集前端指纹（post-AEC / pre-DNR tap）。
/// <see cref="FrontendFingerprint"/> 格式串与已落盘的 <c>.speaker.v4.json</c> 保持逐字节兼容。
/// </summary>
internal sealed record IdentityCaptureDescriptor(
    string TapId,
    int SampleRate,
    int Channels,
    string CaptureProcessorId,
    string CaptureProcessorDigest,
    string ModelDigest,
    string FrontendFingerprint,
    string CaptureDeviceId = IdentityCaptureDescriptor.Unknown)
{
    public const string PostCaptureProcessorTapId = "post-capture-processor-pre-independent-dnr-v1";
    public const string Unknown = "unknown";
    public const string NoCaptureProcessor = "none";

    public static IdentityCaptureDescriptor Create(
        int sampleRate,
        int channels,
        SampleFormat sampleFormat,
        bool highPassFilterEnabled,
        bool captureProcessorEnabled,
        string? captureProcessorId,
        string? captureProcessorDigest = null,
        string? modelDigest = null,
        string? captureDeviceId = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        string processorId = NormalizeProcessorField(captureProcessorEnabled, captureProcessorId);
        string processorDigest = NormalizeProcessorField(captureProcessorEnabled, captureProcessorDigest);
        string model = NormalizeProcessorField(captureProcessorEnabled, modelDigest);
        string deviceId = string.IsNullOrWhiteSpace(captureDeviceId) ? Unknown : captureDeviceId.Trim();
        string channelText = channels == 1 ? "mono" : FormattableString.Invariant($"{channels}ch");
        string hpfText = highPassFilterEnabled ? "on" : "off";
        string formatText = sampleFormat.ToString().ToLowerInvariant();
        string fingerprint = FormattableString.Invariant(
            $"{PostCaptureProcessorTapId}|{sampleRate}|{channelText}|{formatText}|hpf={hpfText}|aec={processorId}|aecDigest={processorDigest}|model={model}");

        return new IdentityCaptureDescriptor(PostCaptureProcessorTapId, sampleRate, channels, processorId, processorDigest, model, fingerprint, deviceId);
    }

    private static string NormalizeProcessorField(bool enabled, string? value)
        => !enabled ? NoCaptureProcessor : string.IsNullOrWhiteSpace(value) ? Unknown : value.Trim();
}
