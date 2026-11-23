using System.Numerics;

namespace VoiceBox.DNR.GRENet.Internal;

internal sealed class StreamingIstft
{
    private readonly int _windowSize;
    private readonly int _hopSize;
    private readonly int _warmupFrames;
    private readonly float[] _window;
    private readonly float[] _windowSquared;
    private readonly float[] _steadyOlaNorm;
    private readonly RealDft _dft;
    private readonly float[] _ola;
    private readonly float[] _olaNorm;
    private readonly float[] _frame;
    private int _framesPushed;

    public StreamingIstft(int windowSize, int hopSize, RealDft dft)
    {
        if (windowSize <= 0 || hopSize <= 0 || hopSize > windowSize)
        {
            throw new ArgumentOutOfRangeException(nameof(hopSize));
        }

        ArgumentNullException.ThrowIfNull(dft);
        if (dft.BinCount != windowSize / 2 + 1)
        {
            throw new ArgumentException("DFT size does not match ISTFT size.", nameof(dft));
        }

        _windowSize = windowSize;
        _hopSize = hopSize;
        _warmupFrames = (windowSize + hopSize - 1) / hopSize - 1;
        _dft = dft;
        _window = new float[windowSize];
        _windowSquared = new float[windowSize];
        for (int i = 0; i < windowSize; i++)
        {
            float value = 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / windowSize);
            _window[i] = value;
            _windowSquared[i] = value * value;
        }

        _ola = new float[windowSize];
        _olaNorm = new float[windowSize];
        _frame = new float[windowSize];

        // Precompute exact steady-state OLA normalization denominator for frames >= _warmupFrames.
        var normSim = new float[windowSize];
        for (int step = 0; step <= _warmupFrames; step++)
        {
            Array.Copy(normSim, hopSize, normSim, 0, windowSize - hopSize);
            Array.Clear(normSim, windowSize - hopSize, hopSize);
            for (int i = 0; i < windowSize; i++)
            {
                normSim[i] += _windowSquared[i];
            }
        }

        _steadyOlaNorm = new float[hopSize];
        for (int i = 0; i < hopSize; i++)
        {
            _steadyOlaNorm[i] = MathF.Max(normSim[i], 1e-4f);
        }
    }

    public void Push(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, Span<float> output)
    {
        if (real.Length != _dft.BinCount || imaginary.Length != _dft.BinCount || output.Length != _hopSize)
        {
            throw new ArgumentException("Unexpected ISTFT buffer length.");
        }

        _dft.Inverse(real, imaginary, _frame);
        Array.Copy(_ola, _hopSize, _ola, 0, _windowSize - _hopSize);
        Array.Clear(_ola, _windowSize - _hopSize, _hopSize);

        int simdWidth = Vector<float>.Count;
        int i = 0;
        for (; i + simdWidth <= _windowSize; i += simdWidth)
        {
            (new Vector<float>(_ola, i) + new Vector<float>(_frame, i) * new Vector<float>(_window, i)).CopyTo(_ola, i);
        }

        for (; i < _windowSize; i++)
        {
            _ola[i] += _frame[i] * _window[i];
        }

        if (_framesPushed >= _warmupFrames)
        {
            int j = 0;
            for (; j + simdWidth <= _hopSize; j += simdWidth)
            {
                (new Vector<float>(_ola, j) / new Vector<float>(_steadyOlaNorm, j)).CopyTo(output.Slice(j, simdWidth));
            }

            for (; j < _hopSize; j++)
            {
                output[j] = _ola[j] / _steadyOlaNorm[j];
            }
        }
        else
        {
            Array.Copy(_olaNorm, _hopSize, _olaNorm, 0, _windowSize - _hopSize);
            Array.Clear(_olaNorm, _windowSize - _hopSize, _hopSize);
            for (int j = 0; j < _windowSize; j++)
            {
                _olaNorm[j] += _windowSquared[j];
            }

            for (int j = 0; j < _hopSize; j++)
            {
                output[j] = _ola[j] / MathF.Max(_olaNorm[j], 1e-4f);
            }

            _framesPushed++;
        }
    }

    public void Reset()
    {
        Array.Clear(_ola);
        Array.Clear(_olaNorm);
        _framesPushed = 0;
    }
}
