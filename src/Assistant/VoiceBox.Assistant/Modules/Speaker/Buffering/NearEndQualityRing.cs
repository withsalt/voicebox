using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Allocation-free 10ms frame metadata ring storing render RMS, linear-AEC convergence, and DTD
/// near-end/echo quality keyed by <c>(StreamEpoch, FrameIndex)</c>. Order-independent across
/// capture, linear-AEC, and DTD arrival; fails closed on render-active frames whose DTD verdict
/// has not resolved yet.
/// </summary>
internal sealed class NearEndQualityRing
{
    private const byte FlagHasDtd = 1;
    private const byte FlagIsNearEnd = 2;
    private const byte FlagIsEchoLike = 4;
    private const byte FlagHasLinearAec = 8;

    private readonly FrameMeta[] _frames;
    private readonly int _frameSamples;

    public NearEndQualityRing(int capacitySamples, int frameSamples)
    {
        _frameSamples = frameSamples;
        int frameCapacity = Math.Max(4, (capacitySamples + frameSamples - 1) / frameSamples + 4);
        _frames = new FrameMeta[frameCapacity];
        Reset();
    }

    public void Reset()
    {
        for (int i = 0; i < _frames.Length; i++)
            _frames[i] = new FrameMeta(0, long.MinValue, 0f, -1f, 0);
    }

    public void StampRender(long streamEpoch, long startSample, long endSampleExclusive, float renderRms)
    {
        if (streamEpoch <= 0 || endSampleExclusive <= startSample)
            return;

        long firstFrame = startSample / _frameSamples;
        long lastFrame = (endSampleExclusive - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            ref FrameMeta meta = ref _frames[FrameSlot(frameIndex)];
            meta = meta.StreamEpoch == streamEpoch && meta.FrameIndex == frameIndex
                ? meta with { RenderRms = Math.Max(meta.RenderRms, renderRms) }
                : new FrameMeta(streamEpoch, frameIndex, renderRms, -1f, 0);
        }
    }

    public void StampLinearAec(long streamEpoch, long startSample, long endSampleExclusive, bool isConverged)
    {
        if (streamEpoch <= 0 || endSampleExclusive <= startSample)
            return;

        long firstFrame = startSample / _frameSamples;
        long lastFrame = (endSampleExclusive - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            ref FrameMeta meta = ref _frames[FrameSlot(frameIndex)];
            if (meta.StreamEpoch == streamEpoch && meta.FrameIndex == frameIndex)
            {
                byte flags = isConverged ? (byte)(meta.Flags | FlagHasLinearAec) : (byte)(meta.Flags & ~FlagHasLinearAec);
                meta = meta with { Flags = flags };
            }
            else
            {
                meta = new FrameMeta(streamEpoch, frameIndex, 0f, -1f, isConverged ? FlagHasLinearAec : (byte)0);
            }
        }
    }

    public void RecordNearEndQuality(in SpeakerNearEndFrameQuality quality, bool hasStream, long currentEpoch, long retainedStart)
    {
        if (quality.StreamEpoch <= 0 || quality.EndSampleExclusive <= quality.StartSample)
            return;
        if (hasStream && quality.StreamEpoch < currentEpoch)
            return;

        long start = hasStream && quality.StreamEpoch == currentEpoch ? Math.Max(quality.StartSample, retainedStart) : quality.StartSample;
        long end = quality.EndSampleExclusive;
        if (end <= start)
            return;

        float probability = float.IsFinite(quality.NearEndProbability) ? Math.Clamp(quality.NearEndProbability, 0f, 1f) : -1f;
        byte dtdFlags = FlagHasDtd;
        if (quality.IsNearEndSpeech)
            dtdFlags |= FlagIsNearEnd;
        if (quality.IsEchoLike)
            dtdFlags |= FlagIsEchoLike;

        long firstFrame = start / _frameSamples;
        long lastFrame = (end - 1) / _frameSamples;
        firstFrame = Math.Max(firstFrame, lastFrame - _frames.Length + 1);
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            ref FrameMeta meta = ref _frames[FrameSlot(frameIndex)];
            bool same = meta.StreamEpoch == quality.StreamEpoch && meta.FrameIndex == frameIndex;
            float existingRenderRms = same ? meta.RenderRms : 0f;
            byte existingLinearFlag = same ? (byte)(meta.Flags & FlagHasLinearAec) : (byte)0;
            meta = new FrameMeta(quality.StreamEpoch, frameIndex, existingRenderRms, probability, (byte)(dtdFlags | existingLinearFlag));
        }
    }

    public bool TryGetFrameMeta(long streamEpoch, long sample, out FrameMeta meta)
    {
        long frameIndex = sample / _frameSamples;
        meta = _frames[FrameSlot(frameIndex)];
        return meta.StreamEpoch == streamEpoch && meta.FrameIndex == frameIndex;
    }

    public static bool HasDtd(in FrameMeta meta) => (meta.Flags & FlagHasDtd) != 0;

    public static bool IsNearEndSpeech(in FrameMeta meta) => (meta.Flags & FlagIsNearEnd) != 0;

    public static bool IsEchoLike(in FrameMeta meta) => (meta.Flags & FlagIsEchoLike) != 0;

    public static bool HasLinearAec(in FrameMeta meta) => (meta.Flags & FlagHasLinearAec) != 0;

    /// <summary>
    /// Echo-masking predicate (fail-closed): explicitly echo-like frames are always masked;
    /// render-active frames are masked unless DTD has resolved with near-end confirmation or
    /// probability >= <paramref name="minNearEndProbability"/>.
    /// </summary>
    public static bool IsEchoMasked(in FrameMeta meta, float minNearEndProbability, float renderActiveRms)
    {
        if ((meta.Flags & FlagIsEchoLike) != 0)
            return true;
        if ((meta.Flags & FlagIsNearEnd) != 0)
            return false;
        if (meta.RenderRms < renderActiveRms)
            return false;
        return (meta.Flags & FlagHasDtd) == 0 || meta.NearEndProbability < minNearEndProbability;
    }

    private int FrameSlot(long frameIndex)
    {
        int slot = (int)(frameIndex % _frames.Length);
        return slot < 0 ? slot + _frames.Length : slot;
    }

    internal readonly record struct FrameMeta(long StreamEpoch, long FrameIndex, float RenderRms, float NearEndProbability, byte Flags);
}
