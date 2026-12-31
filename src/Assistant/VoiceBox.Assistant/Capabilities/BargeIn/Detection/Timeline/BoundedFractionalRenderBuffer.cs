using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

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

        int capacity = _samples.Length;
        if (samples.Length >= capacity)
        {
            int skip = samples.Length - capacity;
            samples.Slice(skip, capacity).CopyTo(_samples);
            _writeIndex = 0;
            _count = capacity;
            _startSample = checked(startSample + skip);
            _endSampleExclusive = checked(startSample + samples.Length);
            return;
        }

        int first = Math.Min(samples.Length, capacity - _writeIndex);
        samples.Slice(0, first).CopyTo(_samples.AsSpan(_writeIndex, first));
        int remaining = samples.Length - first;
        if (remaining > 0)
            samples.Slice(first, remaining).CopyTo(_samples.AsSpan(0, remaining));
        _writeIndex += samples.Length;
        if (_writeIndex >= capacity)
            _writeIndex -= capacity;
        int overflow = _count + samples.Length - capacity;
        if (overflow > 0)
        {
            _count = capacity;
            _startSample = checked(_startSample + overflow);
        }
        else
        {
            _count += samples.Length;
        }
        _endSampleExclusive = checked(_endSampleExclusive + samples.Length);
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
        if (!interpolate)
        {
            int first = Math.Min(destination.Length, capacity - index);
            samples.AsSpan(index, first).CopyTo(destination);
            if (first < destination.Length)
                samples.AsSpan(0, destination.Length - first).CopyTo(destination.Slice(first));
            return true;
        }

        float frac = (float)fraction;
        int beforeWrap = Math.Min(destination.Length, capacity - 1 - index);
        if (beforeWrap > 0)
            InterpolateContiguous(samples.AsSpan(index, beforeWrap + 1), destination.Slice(0, beforeWrap), frac);

        if (beforeWrap < destination.Length)
        {
            float lastSample = samples[capacity - 1];
            destination[beforeWrap] = lastSample + (samples[0] - lastSample) * frac;
            int written = beforeWrap + 1;
            int afterWrap = destination.Length - written;
            if (afterWrap > 0)
                InterpolateContiguous(samples.AsSpan(0, afterWrap + 1), destination.Slice(written, afterWrap), frac);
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

    private static void InterpolateContiguous(ReadOnlySpan<float> src, Span<float> dst, float frac)
    {
        int i = 0;
        int len = dst.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(src);
        ref float dstRef = ref MemoryMarshal.GetReference(dst);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            int step = Vector<float>.Count;
            Vector<float> vFrac = new(frac);
            int limit = len - step;
            for (; i <= limit; i += step)
            {
                Vector<float> v0 = Vector.LoadUnsafe(ref srcRef, (nuint)i);
                Vector<float> v1 = Vector.LoadUnsafe(ref srcRef, (nuint)(i + 1));
                Vector.StoreUnsafe(v0 + (v1 - v0) * vFrac, ref dstRef, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            float c = Unsafe.Add(ref srcRef, i);
            Unsafe.Add(ref dstRef, i) = c + (Unsafe.Add(ref srcRef, i + 1) - c) * frac;
        }
    }
}
