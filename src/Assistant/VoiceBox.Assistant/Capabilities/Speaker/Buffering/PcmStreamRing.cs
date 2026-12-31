namespace VoiceBox.Assistant.Capabilities.Speaker.Buffering;

/// <summary>单调样本坐标的循环 PCM 缓冲环，附带因果编码器重置代次追踪。</summary>
internal sealed class PcmStreamRing(int capacity)
{
    private readonly float[] _ring = new float[capacity];

    public bool Active { get; private set; }
    public long Epoch { get; private set; }
    public long SegmentStart { get; private set; }
    public long RetainedStart { get; private set; }
    public long RawEnd { get; private set; }
    public long PoppedEnd { get; private set; }
    public int Generation { get; private set; }
    public bool ResetPending { get; private set; }
    public long UnpoppedSamples => RawEnd - PoppedEnd;

    public void StartNewStream(long epoch, long startSample)
    {
        Active = true;
        Epoch = epoch;
        SegmentStart = startSample;
        RetainedStart = startSample;
        RawEnd = startSample;
        PoppedEnd = startSample;
        Generation++;
        ResetPending = true;
    }

    public void MarkInvalidSegment()
    {
        Generation++;
        ResetPending = true;
        SegmentStart = RawEnd;
        PoppedEnd = RawEnd;
    }

    public void HandleDiscontinuity(long startSample, bool backwardJump)
    {
        if (backwardJump)
        {
            RetainedStart = startSample;
            RawEnd = startSample;
        }

        SegmentStart = startSample;
        PoppedEnd = startSample;
        Generation++;
        ResetPending = true;
    }

    public bool Append(ReadOnlySpan<float> audio, long rangeStart, long rangeEnd, out long writtenStart)
    {
        bool reset = false;
        if (audio.Length >= _ring.Length)
        {
            audio = audio.Slice(audio.Length - _ring.Length);
            writtenStart = rangeEnd - _ring.Length;
            RetainedStart = writtenStart;
            if (writtenStart > PoppedEnd)
            {
                SegmentStart = writtenStart;
                PoppedEnd = writtenStart;
                Generation++;
                ResetPending = true;
                reset = true;
            }
        }
        else
        {
            writtenStart = rangeStart;
        }

        CopyIn(audio, writtenStart);
        RawEnd = rangeEnd;
        long floor = RawEnd - _ring.Length;
        if (RetainedStart < floor)
            RetainedStart = floor;
        if (PoppedEnd < RetainedStart)
        {
            SegmentStart = Math.Max(SegmentStart, RetainedStart);
            PoppedEnd = RetainedStart;
            Generation++;
            ResetPending = true;
            reset = true;
        }

        return reset;
    }

    public void Pop(Span<float> destination, out long epoch, out int generation, out long startSample)
    {
        epoch = Epoch;
        generation = Generation;
        startSample = PoppedEnd;
        CopyOut(destination, startSample);
        PoppedEnd += destination.Length;
    }

    public bool TakeResetPending(out long startSample)
    {
        if (!ResetPending)
        {
            startSample = 0;
            return false;
        }

        ResetPending = false;
        startSample = PoppedEnd;
        return true;
    }

    public void RequestReset()
    {
        Generation++;
        ResetPending = true;
    }

    public void Clear()
    {
        Active = false;
        Epoch = 0;
        SegmentStart = 0;
        RetainedStart = 0;
        RawEnd = 0;
        PoppedEnd = 0;
        Generation++;
        ResetPending = true;
    }

    public void ResetAll()
    {
        Active = false;
        Epoch = 0;
        SegmentStart = 0;
        RetainedStart = 0;
        RawEnd = 0;
        PoppedEnd = 0;
        Generation = 0;
        ResetPending = false;
    }

    private void CopyIn(ReadOnlySpan<float> src, long startSample)
    {
        int cap = _ring.Length;
        int offset = RingIndex(startSample, cap);
        int first = Math.Min(src.Length, cap - offset);
        src.Slice(0, first).CopyTo(_ring.AsSpan(offset, first));
        if (first < src.Length)
            src.Slice(first).CopyTo(_ring.AsSpan(0, src.Length - first));
    }

    private void CopyOut(Span<float> dst, long startSample)
    {
        int cap = _ring.Length;
        int offset = RingIndex(startSample, cap);
        int first = Math.Min(dst.Length, cap - offset);
        _ring.AsSpan(offset, first).CopyTo(dst.Slice(0, first));
        if (first < dst.Length)
            _ring.AsSpan(0, dst.Length - first).CopyTo(dst.Slice(first));
    }

    private static int RingIndex(long sample, int capacity)
    {
        int idx = (int)(sample % capacity);
        return idx < 0 ? idx + capacity : idx;
    }
}