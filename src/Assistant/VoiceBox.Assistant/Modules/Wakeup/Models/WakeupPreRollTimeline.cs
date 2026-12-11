using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Modules.Wakeup.Models;

/// <summary>
/// Bounded wake pre-roll ring buffer plus single capture-timeline anchors used to align KWS
/// estimates and slice replay audio. Lock-free internally; mutated only under <c>WakeupSessionGate._lock</c>.
/// </summary>
internal sealed class WakeupPreRollTimeline
{
    private readonly float[] _buffer;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _replayLeadInMs;

    private int _writeIndex;
    private int _count;

    public WakeupPreRollTimeline(int preRollSamples, int sampleRate, int channels, int replayLeadInMs)
    {
        if (preRollSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(preRollSamples), "Capacity must be >= 0.");

        _buffer = preRollSamples == 0 ? [] : new float[preRollSamples];
        _sampleRate = sampleRate;
        _channels = channels;
        _replayLeadInMs = replayLeadInMs;
    }

    public long WakeDetectorStartCaptureSample { get; private set; }

    public long WakeDetectorStreamEpoch { get; private set; }

    public long PreRollStartCaptureSample { get; private set; }

    public bool OriginPending { get; private set; } = true;

    public void SetOrigin(in CaptureRange range)
    {
        WakeDetectorStartCaptureSample = range.StartSample;
        WakeDetectorStreamEpoch = range.StreamEpoch;
        PreRollStartCaptureSample = range.StartSample;
        OriginPending = false;
    }

    public void ResetOrigin()
    {
        ClearBuffer();
        OriginPending = true;
    }

    public void ClearForDiscontinuity(in CaptureRange range)
    {
        ClearBuffer();
        SetOrigin(in range);
    }

    public void Append(ReadOnlySpan<float> audio, long captureEndSample)
    {
        AppendBuffer(audio);
        PreRollStartCaptureSample = captureEndSample - _count;
    }

    /// <summary>Re-anchors the capture timeline to a consumed or rejected wake event.</summary>
    public void AnchorAt(long captureEndSample)
    {
        WakeDetectorStartCaptureSample = captureEndSample;
        PreRollStartCaptureSample = captureEndSample;
    }

    public void Clear() => ClearBuffer();

    public float[] TakeReplayAudio(ReadOnlySpan<float> trailingAudio, WakeupEventArgs wakeup, WakeupTriggerKind triggerKind)
        => SliceReplayAudio(AppendTrailingAudio(SnapshotAndClearBuffer(), trailingAudio), wakeup, triggerKind);

    public long ComputeWakeStartCaptureSample(WakeupEventArgs wakeup)
        => checked(WakeDetectorStartCaptureSample + wakeup.StartTimeMs * _sampleRate * _channels / 1000);

    public long ComputeWakeEndCaptureSample(long wakeStartSample, WakeupEventArgs wakeup)
        => checked(wakeStartSample + Math.Max(0L, wakeup.DurationMs) * _sampleRate * _channels / 1000);

    public long ComputeCandidateStartCaptureSample(long wakeStartSample)
        => Math.Max(WakeDetectorStartCaptureSample, wakeStartSample - (long)_replayLeadInMs * _sampleRate * _channels / 1000);

    private float[] SliceReplayAudio(float[] audio, WakeupEventArgs wakeup, WakeupTriggerKind triggerKind)
    {
        if (audio.Length == 0)
            return audio;

        long replayStartMs = triggerKind == WakeupTriggerKind.InSessionWakeup ? wakeup.StartTimeMs : wakeup.StartTimeMs - _replayLeadInMs;
        long wakeStartSample = WakeDetectorStartCaptureSample + replayStartMs * _sampleRate * _channels / 1000;
        long offset = wakeStartSample - PreRollStartCaptureSample;
        if (offset <= 0)
            return audio;
        if (offset >= audio.Length)
            return [];
        return audio.AsSpan((int)offset).ToArray();
    }

    private void AppendBuffer(ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty || _buffer.Length == 0)
            return;

        if (audio.Length >= _buffer.Length)
        {
            audio.Slice(audio.Length - _buffer.Length).CopyTo(_buffer);
            _writeIndex = 0;
            _count = _buffer.Length;
            return;
        }

        int first = Math.Min(audio.Length, _buffer.Length - _writeIndex);
        audio.Slice(0, first).CopyTo(_buffer.AsSpan(_writeIndex, first));
        int remaining = audio.Length - first;
        if (remaining > 0)
            audio.Slice(first, remaining).CopyTo(_buffer.AsSpan(0, remaining));

        _writeIndex = (_writeIndex + audio.Length) % _buffer.Length;
        _count = Math.Min(_buffer.Length, _count + audio.Length);
    }

    private float[] SnapshotAndClearBuffer()
    {
        if (_count == 0)
            return [];

        var result = new float[_count];
        int start = (_writeIndex - _count + _buffer.Length) % _buffer.Length;
        int first = Math.Min(_count, _buffer.Length - start);
        Array.Copy(_buffer, start, result, 0, first);
        int remaining = _count - first;
        if (remaining > 0)
            Array.Copy(_buffer, 0, result, first, remaining);

        ClearBuffer();
        return result;
    }

    private void ClearBuffer()
    {
        _writeIndex = 0;
        _count = 0;
    }

    private static float[] AppendTrailingAudio(float[] buffered, ReadOnlySpan<float> trailing)
    {
        if (trailing.IsEmpty)
            return buffered;
        if (buffered.Length == 0)
            return trailing.ToArray();

        var combined = new float[buffered.Length + trailing.Length];
        buffered.CopyTo(combined, 0);
        trailing.CopyTo(combined.AsSpan(buffered.Length));
        return combined;
    }
}
