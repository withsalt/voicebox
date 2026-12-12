namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Precomputed, zero-allocation iterative Radix-2 Cooley-Tukey FFT for real-time DSP stages.
/// </summary>
internal sealed class Radix2Fft
{
    private readonly int _size;
    private readonly int _bits;
    private readonly int[] _bitReverse;
    private readonly double[] _cosTable;
    private readonly double[] _sinTable;

    public Radix2Fft(int size)
    {
        if (size < 2 || (size & (size - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "FFT size must be a power of two >= 2.");

        _size = size;
        _bits = System.Numerics.BitOperations.TrailingZeroCount(size);
        _bitReverse = new int[size];
        for (int i = 0; i < size; i++)
        {
            int x = i;
            int r = 0;
            for (int b = 0; b < _bits; b++)
            {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            _bitReverse[i] = r;
        }

        int half = size >> 1;
        _cosTable = new double[half];
        _sinTable = new double[half];
        double step = 2.0 * Math.PI / size;
        for (int i = 0; i < half; i++)
        {
            double angle = step * i;
            _cosTable[i] = Math.Cos(angle);
            _sinTable[i] = Math.Sin(angle);
        }
    }

    public int Size => _size;

    public static int NextPowerOfTwo(int value)
    {
        if (value <= 2)
            return 2;
        return checked((int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)value));
    }

    public void Forward(double[] real, double[] imag) => Transform(real, imag, inverse: false);

    public void Inverse(double[] real, double[] imag) => Transform(real, imag, inverse: true);

    private void Transform(double[] real, double[] imag, bool inverse)
    {
        if (real.Length < _size || imag.Length < _size)
            throw new ArgumentException($"FFT buffers must have length >= {_size}.");

        int n = _size;
        int[] bitReverse = _bitReverse;
        for (int i = 0; i < n; i++)
        {
            int j = bitReverse[i];
            if (j > i)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imag[i], imag[j]) = (imag[j], imag[i]);
            }
        }

        double[] cosTable = _cosTable;
        double[] sinTable = _sinTable;
        double sign = inverse ? 1.0 : -1.0;

        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            int tableStep = n / len;
            for (int start = 0; start < n; start += len)
            {
                int tableIndex = 0;
                for (int k = 0; k < half; k++)
                {
                    double wr = cosTable[tableIndex];
                    double wi = sign * sinTable[tableIndex];
                    tableIndex += tableStep;

                    int even = start + k;
                    int odd = even + half;
                    double tr = real[odd] * wr - imag[odd] * wi;
                    double ti = real[odd] * wi + imag[odd] * wr;

                    double er = real[even];
                    double ei = imag[even];
                    real[even] = er + tr;
                    imag[even] = ei + ti;
                    real[odd] = er - tr;
                    imag[odd] = ei - ti;
                }
            }
        }

        if (!inverse)
            return;

        double invN = 1.0 / n;
        for (int i = 0; i < n; i++)
        {
            real[i] *= invN;
            imag[i] *= invN;
        }
    }
}
