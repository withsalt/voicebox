namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

internal sealed class BoundedFractionalRenderBuffer
{
    private readonly float[] _samples;
    private int _writeIndex;
    private int _count;
    private long _startSample;
    private long _endSampleExclusive;

    public BoundedFractionalRenderBuffer(int capacity)
    {
        if (capacity < 2)
            throw new ArgumentOutOfRangeException(nameof(capacity), "Capacity must be at least two samples.");
        _samples = new float[capacity];
    }

    public int Count => _count;

    public long StartSample => _startSample;

    public long EndSampleExclusive => _endSampleExclusive;

    public void Append(ReadOnlySpan<float> samples, long startSample)
    {
        if (startSample < 0)
            throw new ArgumentOutOfRangeException(nameof(startSample));
        if (samples.IsEmpty)
            return;
        if (_count != 0 && startSample != _endSampleExclusive)
            throw new InvalidOperationException("Render samples must be appended on a continuous timeline.");
        if (_count == 0)
        {
            _startSample = startSample;
            _endSampleExclusive = startSample;
            _writeIndex = 0;
        }

        int i = 0;
        if (samples.Length > _samples.Length)
        {
            i = samples.Length - _samples.Length;
            Reset();
            _startSample = checked(startSample + i);
            _endSampleExclusive = _startSample;
        }

        for (; i < samples.Length; i++)
        {
            _samples[_writeIndex] = samples[i];
            _writeIndex = (_writeIndex + 1) % _samples.Length;
            if (_count < _samples.Length)
                _count++;
            else
                _startSample++;
            _endSampleExclusive++;
        }
    }

    public void Append(float sample, long startSample)
    {
        if (startSample < 0)
            throw new ArgumentOutOfRangeException(nameof(startSample));
        if (_count != 0 && startSample != _endSampleExclusive)
            throw new InvalidOperationException("Render samples must be appended on a continuous timeline.");
        if (_count == 0)
        {
            _startSample = startSample;
            _endSampleExclusive = startSample;
            _writeIndex = 0;
        }

        _samples[_writeIndex] = sample;
        if (++_writeIndex == _samples.Length)
            _writeIndex = 0;
        if (_count < _samples.Length)
            _count++;
        else
            _startSample++;
        _endSampleExclusive++;
    }

    public bool TryRead(double startSample, Span<float> destination)
    {
        if (!double.IsFinite(startSample) || destination.IsEmpty || _count == 0)
            return false;

        long baseSample;
        double fraction;
        checked
        {
            baseSample = (long)Math.Floor(startSample);
            fraction = startSample - baseSample;
            long lastSample = baseSample + destination.Length - 1;
            long requiredEndExclusive = lastSample + (fraction > 1E-09 ? 2 : 1);
            if (baseSample < _startSample || requiredEndExclusive > _endSampleExclusive)
                return false;
        }

        int capacity = _samples.Length;
        int oldest = (_writeIndex - _count + capacity) % capacity;
        int index = oldest + checked((int)(baseSample - _startSample));
        if (index >= capacity)
            index -= capacity;

        bool interpolate = fraction > 1E-09;
        float[] samples = _samples;
        for (int i = 0; i < destination.Length; i++)
        {
            int next = index + 1 == capacity ? 0 : index + 1;
            float current = samples[index];
            destination[i] = interpolate ? current + (samples[next] - current) * (float)fraction : current;
            index = next;
        }

        return true;
    }

    public void Reset()
    {
        _writeIndex = 0;
        _count = 0;
        _startSample = 0L;
        _endSampleExclusive = 0L;
    }
}
