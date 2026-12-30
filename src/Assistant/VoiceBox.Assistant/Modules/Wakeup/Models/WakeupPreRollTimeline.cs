using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Modules.Wakeup.Models;

/// <summary>
/// Pure integer capture-timeline anchors used to align KWS estimates and compute replay
/// <see cref="AudioSegment"/> windows against the shared <c>AudioBuffer.Processed</c> track without copying PCM.
/// Lock-free internally; mutated only under <c>WakeupSessionGate._lock</c>.
/// </summary>
internal sealed class WakeupPreRollTimeline
{
    private readonly int _preRollSamples;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _replayLeadInMs;

    public WakeupPreRollTimeline(int preRollSamples, int sampleRate, int channels, int replayLeadInMs)
    {
        if (preRollSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(preRollSamples), "Capacity must be >= 0.");

        _preRollSamples = preRollSamples;
        _sampleRate = sampleRate;
        _channels = channels;
        _replayLeadInMs = replayLeadInMs;
    }

    public long WakeDetectorStartCaptureSample { get; private set; }

    public long WakeDetectorStreamEpoch { get; private set; }

    public long PreRollFloorSample { get; private set; }

    public bool OriginPending { get; private set; } = true;

    public void SetOrigin(in CaptureRange range)
    {
        WakeDetectorStartCaptureSample = range.StartSample;
        WakeDetectorStreamEpoch = range.StreamEpoch;
        PreRollFloorSample = range.StartSample;
        OriginPending = false;
    }

    public void ResetOrigin()
    {
        WakeDetectorStartCaptureSample = 0;
        WakeDetectorStreamEpoch = 0;
        PreRollFloorSample = 0;
        OriginPending = true;
    }

    public void ClearForDiscontinuity(in CaptureRange range) => SetOrigin(in range);

    public void AdvancePreRollFloor(long captureEndSample)
    {
        long candidateFloor = Math.Max(0L, captureEndSample - _preRollSamples);
        if (candidateFloor > PreRollFloorSample)
            PreRollFloorSample = candidateFloor;
    }

    /// <summary>Re-anchors the capture timeline to a consumed or rejected wake event.</summary>
    public void AnchorAt(long captureEndSample)
    {
        WakeDetectorStartCaptureSample = captureEndSample;
        PreRollFloorSample = captureEndSample;
    }

    /// <summary>
    /// Computes the exact replay <see cref="AudioSegment"/> covering the wake word and trailing audio.
    /// Pass <paramref name="preRollReferenceEndSample"/> equal to the current frame's start when consuming
    /// a pending wake before advancing the pre-roll floor (preserving full pre-roll plus trailing frame),
    /// or equal to <paramref name="captureEndSample"/> after advancing.
    /// </summary>
    public AudioSegment ComputeReplaySegment(long preRollReferenceEndSample, long captureEndSample, WakeupEventArgs wakeup, WakeupTriggerKind triggerKind)
    {
        if (OriginPending || WakeDetectorStreamEpoch <= 0 || captureEndSample <= 0)
            return AudioSegment.Empty;

        long replayStartMs = triggerKind == WakeupTriggerKind.InSessionWakeup ? wakeup.StartTimeMs : wakeup.StartTimeMs - _replayLeadInMs;
        long wakeStartSample = checked(WakeDetectorStartCaptureSample + replayStartMs * _sampleRate * _channels / 1000);
        if (wakeStartSample >= captureEndSample)
            return AudioSegment.Empty;

        long effectivePreRollFloor = Math.Max(PreRollFloorSample, Math.Max(0L, preRollReferenceEndSample - _preRollSamples));
        long startSample = Math.Max(effectivePreRollFloor, wakeStartSample);
        if (startSample >= captureEndSample)
            return AudioSegment.Empty;

        return new AudioSegment(WakeDetectorStreamEpoch, startSample, captureEndSample);
    }

    public long ComputeWakeStartCaptureSample(WakeupEventArgs wakeup)
        => checked(WakeDetectorStartCaptureSample + wakeup.StartTimeMs * _sampleRate * _channels / 1000);

    public long ComputeWakeEndCaptureSample(long wakeStartSample, WakeupEventArgs wakeup)
        => checked(wakeStartSample + Math.Max(0L, wakeup.DurationMs) * _sampleRate * _channels / 1000);

    public long ComputeCandidateStartCaptureSample(long wakeStartSample)
        => Math.Max(WakeDetectorStartCaptureSample, wakeStartSample - (long)_replayLeadInMs * _sampleRate * _channels / 1000);
}
