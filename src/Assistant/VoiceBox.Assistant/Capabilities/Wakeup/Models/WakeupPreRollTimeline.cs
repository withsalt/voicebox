using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Models;

/// <summary>
/// 纯整数采集时间轴锚点计算器：对齐 KWS 估计坐标并在不拷贝 PCM 的前提下计算 <c>AudioBuffer.Processed</c> 重放窗。
/// 仅在 <c>WakeupSessionGate</c> 单锁保护下变更。
/// </summary>
internal sealed class WakeupPreRollTimeline
{
    private readonly int _preRollSamples;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _speakerLeadInMs;
    private readonly long _postWakeTailGuardSamples;

    public WakeupPreRollTimeline(int preRollSamples, int sampleRate, int channels, int speakerLeadInMs, int postWakeTailGuardMs = 0)
    {
        if (preRollSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(preRollSamples), "Capacity must be >= 0.");
        if (speakerLeadInMs < 0)
            throw new ArgumentOutOfRangeException(nameof(speakerLeadInMs), "Lead-in must be >= 0.");
        if (postWakeTailGuardMs < 0)
            throw new ArgumentOutOfRangeException(nameof(postWakeTailGuardMs), "Tail guard must be >= 0.");

        _preRollSamples = preRollSamples;
        _sampleRate = sampleRate;
        _channels = channels;
        _speakerLeadInMs = speakerLeadInMs;
        _postWakeTailGuardSamples = (long)postWakeTailGuardMs * sampleRate * channels / 1000;
    }

    public long WakeDetectorStartCaptureSample { get; private set; }

    public long WakeDetectorStreamEpoch { get; private set; }

    public long PreRollFloorSample { get; private set; }

    public long ExpectedNextSample { get; private set; }

    public bool OriginPending { get; private set; } = true;

    public void SetOrigin(in CaptureRange range)
    {
        WakeDetectorStartCaptureSample = range.StartSample;
        WakeDetectorStreamEpoch = range.StreamEpoch;
        PreRollFloorSample = range.StartSample;
        ExpectedNextSample = range.StartSample;
        OriginPending = false;
    }

    public void ResetOrigin()
    {
        WakeDetectorStartCaptureSample = 0;
        WakeDetectorStreamEpoch = 0;
        PreRollFloorSample = 0;
        ExpectedNextSample = 0;
        OriginPending = true;
    }

    public void ClearForDiscontinuity(in CaptureRange range) => SetOrigin(in range);

    public void AdvanceObservedEnd(long captureEndSample) => ExpectedNextSample = captureEndSample;

    public void AdvancePreRollFloor(long captureEndSample)
    {
        long candidateFloor = Math.Max(0L, captureEndSample - _preRollSamples);
        if (candidateFloor > PreRollFloorSample)
            PreRollFloorSample = candidateFloor;
    }

    public void AnchorAt(long captureEndSample)
    {
        WakeDetectorStartCaptureSample = captureEndSample;
        PreRollFloorSample = captureEndSample;
        ExpectedNextSample = captureEndSample;
    }

    public AudioSegment ComputeReplaySegment(long preRollReferenceEndSample, long captureEndSample, WakeupEventArgs wakeup)
    {
        if (OriginPending || WakeDetectorStreamEpoch <= 0 || captureEndSample <= 0)
            return AudioSegment.Empty;

        long wakeStartSample = ComputeWakeStartCaptureSample(wakeup);
        long wakeEndSample = ComputeWakeEndCaptureSample(wakeStartSample, wakeup);
        long postWakeStartSample = checked(wakeEndSample + _postWakeTailGuardSamples);
        if (postWakeStartSample >= captureEndSample)
            return AudioSegment.Empty;

        long effectivePreRollFloor = Math.Max(PreRollFloorSample, Math.Max(0L, preRollReferenceEndSample - _preRollSamples));
        long startSample = Math.Max(effectivePreRollFloor, postWakeStartSample);
        if (startSample >= captureEndSample)
            return AudioSegment.Empty;

        return new AudioSegment(WakeDetectorStreamEpoch, startSample, captureEndSample);
    }

    public long ComputeWakeStartCaptureSample(WakeupEventArgs wakeup)
        => checked(WakeDetectorStartCaptureSample + Math.Max(0L, wakeup.StartTimeMs) * _sampleRate * _channels / 1000);

    public long ComputeWakeEndCaptureSample(long wakeStartSample, WakeupEventArgs wakeup)
        => checked(wakeStartSample + Math.Max(0L, wakeup.DurationMs) * _sampleRate * _channels / 1000);

    public long ComputePostWakeGuardEndSample(WakeupEventArgs wakeup, long captureEndSample)
    {
        if (OriginPending || WakeDetectorStreamEpoch <= 0 || captureEndSample <= WakeDetectorStartCaptureSample)
            return 0;

        long clampedWakeEndSample = ComputeClampedWakeEndCaptureSample(wakeup, captureEndSample);
        return checked(clampedWakeEndSample + _postWakeTailGuardSamples);
    }

    public long ComputeClampedWakeEndCaptureSample(WakeupEventArgs wakeup, long captureEndSample)
    {
        if (OriginPending || WakeDetectorStreamEpoch <= 0 || captureEndSample <= WakeDetectorStartCaptureSample)
            return captureEndSample;

        long wakeStartSample = ComputeWakeStartCaptureSample(wakeup);
        long wakeEndSample = ComputeWakeEndCaptureSample(wakeStartSample, wakeup);
        return Math.Clamp(wakeEndSample, WakeDetectorStartCaptureSample, captureEndSample);
    }

    public long ComputeCandidateStartCaptureSample(long wakeStartSample)
        => Math.Max(WakeDetectorStartCaptureSample, wakeStartSample - (long)_speakerLeadInMs * _sampleRate * _channels / 1000);
}
