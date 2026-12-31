namespace VoiceBox.Assistant.Capabilities.Speaker.Streaming;

/// <summary>
/// 预分配循环缓冲（比特级保真）：存储因果 20ms 流式编码器输出 <c>(h_t, w_t, q_t, stepRms)</c>
/// 及其源样本起始坐标与 <c>(StreamEpoch, ResetGeneration)</c> 隔离栅栏，严禁跨越因果重置混池。
/// </summary>
internal sealed class StreamingFrameRing
{
    private readonly int _capacitySteps;
    private readonly int _frameEmbeddingDim;
    private readonly int _stepSamples;
    private readonly int _stepSupportSamples;
    private readonly float[] _h;
    private readonly float[] _w;
    private readonly float[] _q;
    private readonly float[] _rms;
    private readonly long[] _startSample;
    private readonly long[] _streamEpoch;
    private readonly int[] _resetGen;
    private long _totalWritten;

    public StreamingFrameRing(int capacitySteps, int frameEmbeddingDim, int stepSamples, int stepSupportSamples)
    {
        if (capacitySteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacitySteps));
        if (frameEmbeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(frameEmbeddingDim));
        if (stepSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(stepSamples));
        if (stepSupportSamples < stepSamples)
            throw new ArgumentOutOfRangeException(nameof(stepSupportSamples));

        _capacitySteps = capacitySteps;
        _frameEmbeddingDim = frameEmbeddingDim;
        _stepSamples = stepSamples;
        _stepSupportSamples = stepSupportSamples;
        _h = new float[checked(capacitySteps * frameEmbeddingDim)];
        _w = new float[checked(capacitySteps * frameEmbeddingDim)];
        _q = new float[capacitySteps];
        _rms = new float[capacitySteps];
        _startSample = new long[capacitySteps];
        _streamEpoch = new long[capacitySteps];
        _resetGen = new int[capacitySteps];
        Clear();
    }

    public int CapacitySteps => _capacitySteps;
    public int FrameEmbeddingDimension => _frameEmbeddingDim;
    public int StepSamples => _stepSamples;
    public int StepSupportSamples => _stepSupportSamples;
    public long TotalWritten => _totalWritten;

    public void Clear()
    {
        _totalWritten = 0;
        Array.Fill(_startSample, long.MinValue);
        Array.Clear(_streamEpoch);
        Array.Clear(_resetGen);
    }

    public void AppendSteps(
        long streamEpoch,
        int resetGen,
        long firstStepStartSample,
        int stepCount,
        ReadOnlySpan<float> srcH,
        ReadOnlySpan<float> srcW,
        ReadOnlySpan<float> srcQ,
        ReadOnlySpan<float> srcRms)
    {
        if (stepCount <= 0)
            return;

        int dim = _frameEmbeddingDim;
        for (int i = 0; i < stepCount; i++)
        {
            long ord = _totalWritten++;
            int slot = (int)(ord % _capacitySteps);
            int dstOff = slot * dim;
            int srcOff = i * dim;
            srcH.Slice(srcOff, dim).CopyTo(_h.AsSpan(dstOff, dim));
            srcW.Slice(srcOff, dim).CopyTo(_w.AsSpan(dstOff, dim));
            _q[slot] = srcQ[i];
            _rms[slot] = srcRms[i];
            _startSample[slot] = checked(firstStepStartSample + (long)i * _stepSamples);
            _streamEpoch[slot] = streamEpoch;
            _resetGen[slot] = resetGen;
        }
    }

    public int CollectMatchingSlots(
        long streamEpoch,
        long intervalStart,
        long intervalEnd,
        Span<int> dstSlots,
        out int anchorResetGen,
        out int totalEpochStepsInInterval)
    {
        anchorResetGen = 0;
        totalEpochStepsInInterval = 0;
        if (_totalWritten == 0 || intervalEnd <= intervalStart || dstSlots.IsEmpty)
            return 0;

        long oldestOrd = Math.Max(0, _totalWritten - _capacitySteps);
        bool hasAnchor = false;
        long latestMatchOrd = -1;
        for (long ord = _totalWritten - 1; ord >= oldestOrd; ord--)
        {
            int slot = (int)(ord % _capacitySteps);
            if (_streamEpoch[slot] != streamEpoch)
                continue;
            long stepStart = _startSample[slot];
            if (stepStart == long.MinValue)
                continue;
            long stepSupportEnd = stepStart + _stepSupportSamples;
            if (stepSupportEnd > intervalEnd)
                continue;
            if (stepStart < intervalStart)
                break;

            totalEpochStepsInInterval++;
            if (!hasAnchor)
            {
                anchorResetGen = _resetGen[slot];
                hasAnchor = true;
                latestMatchOrd = ord;
            }
        }

        if (!hasAnchor)
            return 0;

        int count = 0;
        for (long ord = latestMatchOrd; ord >= oldestOrd && count < dstSlots.Length; ord--)
        {
            int slot = (int)(ord % _capacitySteps);
            if (_streamEpoch[slot] != streamEpoch || _resetGen[slot] != anchorResetGen)
                break;
            long stepStart = _startSample[slot];
            if (stepStart < intervalStart)
                break;
            if (stepStart + _stepSupportSamples > intervalEnd)
                continue;
            dstSlots[count++] = slot;
        }

        dstSlots.Slice(0, count).Reverse();
        return count;
    }

    public long GetStepStartSample(int slot) => _startSample[slot];
    public float GetStepQualityQ(int slot) => _q[slot];
    public float GetStepRms(int slot) => _rms[slot];
    public ReadOnlySpan<float> GetStepH(int slot) => _h.AsSpan(slot * _frameEmbeddingDim, _frameEmbeddingDim);
    public ReadOnlySpan<float> GetStepW(int slot) => _w.AsSpan(slot * _frameEmbeddingDim, _frameEmbeddingDim);
}