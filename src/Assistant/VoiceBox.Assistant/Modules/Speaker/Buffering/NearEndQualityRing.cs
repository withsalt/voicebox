using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Allocation-free 10ms frame metadata ring storing render RMS and DTD near-end/echo quality,
/// paired with a bounded pending queue for DTD observations that arrive before their buffered AEC audio.
/// </summary>
internal sealed class NearEndQualityRing
{
    private const byte FlagHasDtd = 1;
    private const byte FlagIsNearEnd = 2;
    private const byte FlagIsEchoLike = 4;
    private const byte FlagHasLinearAec = 8;

    private readonly FrameMeta[] _frames;
    private readonly SpeakerNearEndFrameQuality[] _pending;
    private readonly int _frameSamples;
    private long _pendingEpoch;
    private int _pendingHead;
    private int _pendingCount;

    public NearEndQualityRing(int capacitySamples, int frameSamples)
    {
        _frameSamples = frameSamples;
        int frameCapacity = Math.Max(4, (capacitySamples + frameSamples - 1) / frameSamples + 4);
        _frames = new FrameMeta[frameCapacity];
        _pending = new SpeakerNearEndFrameQuality[frameCapacity];
        ResetFrames();
    }

    public void ResetFrames()
    {
        for (int i = 0; i < _frames.Length; i++)
            _frames[i] = new FrameMeta(long.MinValue, 0f, -1f, 0);
    }

    public void ResetPending()
    {
        _pendingEpoch = 0;
        _pendingHead = 0;
        _pendingCount = 0;
    }

    public void ResetPendingIfEpochMismatch(long streamEpoch)
    {
        if (_pendingEpoch != streamEpoch)
            ResetPending();
    }

    public void StampRender(long startSample, long endSampleExclusive, float renderRms)
    {
        if (endSampleExclusive <= startSample)
            return;

        long firstFrame = startSample / _frameSamples;
        long lastFrame = (endSampleExclusive - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            int slot = FrameSlot(frameIndex);
            ref FrameMeta meta = ref _frames[slot];
            meta = meta.FrameIndex == frameIndex
                ? meta with
                {
                    RenderRms = Math.Max(meta.RenderRms, renderRms),
                }
                : new FrameMeta(frameIndex, renderRms, -1f, 0);
        }
    }

    public void StampLinearAec(long startSample, long endSampleExclusive, bool isConverged)
    {
        if (endSampleExclusive <= startSample)
            return;

        long firstFrame = startSample / _frameSamples;
        long lastFrame = (endSampleExclusive - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            int slot = FrameSlot(frameIndex);
            ref FrameMeta meta = ref _frames[slot];
            if (meta.FrameIndex == frameIndex)
            {
                byte flags = isConverged ? (byte)(meta.Flags | FlagHasLinearAec) : (byte)(meta.Flags & ~FlagHasLinearAec);
                meta = meta with
                {
                    Flags = flags,
                };
            }
            else
            {
                meta = new FrameMeta(frameIndex, 0f, -1f, isConverged ? FlagHasLinearAec : (byte)0);
            }
        }
    }

    public void RecordNearEndQuality(in SpeakerNearEndFrameQuality quality, bool hasStream, long streamEpoch, long retainedStart, long end)
    {
        if (hasStream && quality.StreamEpoch < streamEpoch)
            return;

        if (hasStream && quality.StreamEpoch == streamEpoch)
        {
            StampNearEndQuality(in quality, retainedStart, end);
            if (quality.EndSampleExclusive <= end)
                return;
        }

        EnqueuePending(in quality, hasStream, streamEpoch, end);
    }

    public void ApplyPending(long streamEpoch, long retainedStart, long end)
    {
        if (_pendingEpoch != streamEpoch)
            return;

        int count = _pendingCount;
        for (int i = 0; i < count; i++)
        {
            SpeakerNearEndFrameQuality quality = _pending[_pendingHead];
            _pendingHead = (_pendingHead + 1) % _pending.Length;
            _pendingCount--;
            StampNearEndQuality(in quality, retainedStart, end);
            if (quality.EndSampleExclusive > end)
                EnqueuePending(in quality, hasStream: true, streamEpoch, end);
        }
    }

    public bool TryGetFrameMeta(long sample, out FrameMeta meta)
    {
        long frameIndex = sample / _frameSamples;
        meta = _frames[FrameSlot(frameIndex)];
        return meta.FrameIndex == frameIndex;
    }

    public static bool HasDtd(in FrameMeta meta) => (meta.Flags & FlagHasDtd) != 0;

    public static bool IsNearEndSpeech(in FrameMeta meta) => (meta.Flags & FlagIsNearEnd) != 0;

    public static bool IsEchoLike(in FrameMeta meta) => (meta.Flags & FlagIsEchoLike) != 0;

    public static bool HasLinearAec(in FrameMeta meta) => (meta.Flags & FlagHasLinearAec) != 0;

    public static bool IsEchoMasked(in FrameMeta meta, float minNearEndProbability, float renderActiveRms)
    {
        if ((meta.Flags & FlagIsEchoLike) != 0)
            return true;
        return (meta.Flags & FlagIsNearEnd) == 0
            && meta.RenderRms >= renderActiveRms
            && meta.NearEndProbability >= 0f
            && meta.NearEndProbability < minNearEndProbability;
    }

    private void StampNearEndQuality(in SpeakerNearEndFrameQuality quality, long retainedStart, long end)
    {
        long start = Math.Max(quality.StartSample, retainedStart);
        long clampedEnd = Math.Min(quality.EndSampleExclusive, end);
        if (clampedEnd <= start)
            return;

        float probability = float.IsFinite(quality.NearEndProbability) ? Math.Clamp(quality.NearEndProbability, 0f, 1f) : -1f;
        byte flags = FlagHasDtd;
        if (quality.IsNearEndSpeech)
            flags |= FlagIsNearEnd;
        if (quality.IsEchoLike)
            flags |= FlagIsEchoLike;

        long firstFrame = start / _frameSamples;
        long lastFrame = (clampedEnd - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            int slot = FrameSlot(frameIndex);
            ref FrameMeta meta = ref _frames[slot];
            float existingRenderRms = meta.FrameIndex == frameIndex ? meta.RenderRms : 0f;
            byte existingLinearFlag = meta.FrameIndex == frameIndex ? (byte)(meta.Flags & FlagHasLinearAec) : (byte)0;
            meta = new FrameMeta(frameIndex, existingRenderRms, probability, (byte)(flags | existingLinearFlag));
        }
    }

    private void EnqueuePending(in SpeakerNearEndFrameQuality quality, bool hasStream, long streamEpoch, long end)
    {
        if (_pendingEpoch != quality.StreamEpoch)
        {
            ResetPending();
            _pendingEpoch = quality.StreamEpoch;
        }

        if (_pendingCount == _pending.Length)
        {
            _pendingHead = (_pendingHead + 1) % _pending.Length;
            _pendingCount--;
        }

        int slot = (_pendingHead + _pendingCount) % _pending.Length;
        _pending[slot] = quality with
        {
            StartSample = hasStream && quality.StreamEpoch == streamEpoch ? Math.Max(quality.StartSample, end) : quality.StartSample,
        };
        _pendingCount++;
    }

    private int FrameSlot(long frameIndex)
    {
        int slot = (int)(frameIndex % _frames.Length);
        return slot < 0 ? slot + _frames.Length : slot;
    }

    internal readonly record struct FrameMeta(long FrameIndex, float RenderRms, float NearEndProbability, byte Flags);
}
