using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Precomputed, zero-allocation iterative Radix-2 Cooley-Tukey FFT for real-time DSP stages.
/// </summary>
internal sealed class Radix2Fft
{
    private readonly int _size;
    private readonly int[] _swapLeft;
    private readonly int[] _swapRight;
    private readonly double[] _stageCos;
    private readonly double[] _stagePosSin;
    private readonly double[] _stageNegSin;
    private readonly Radix2Fft? _halfFft;

    public Radix2Fft(int size) : this(size, createHalfFft: true)
    {
    }

    private Radix2Fft(int size, bool createHalfFft)
    {
        if (size < 2 || (size & (size - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "FFT size must be a power of two >= 2.");

        _size = size;
        int bits = BitOperations.TrailingZeroCount(size);

        var swapLeft = new List<int>(size >> 1);
        var swapRight = new List<int>(size >> 1);
        for (int i = 0; i < size; i++)
        {
            int x = i;
            int r = 0;
            for (int b = 0; b < bits; b++)
            {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            if (r > i)
            {
                swapLeft.Add(i);
                swapRight.Add(r);
            }
        }
        _swapLeft = swapLeft.ToArray();
        _swapRight = swapRight.ToArray();

        // Contiguous per-stage twiddle layout: stage with length `len` (half = len >> 1) starts at index `half`.
        _stageCos = new double[size];
        _stagePosSin = new double[size];
        _stageNegSin = new double[size];
        for (int len = 2; len <= size; len <<= 1)
        {
            int half = len >> 1;
            double step = 2.0 * Math.PI / len;
            for (int k = 0; k < half; k++)
            {
                double angle = step * k;
                double c = Math.Cos(angle);
                double s = Math.Sin(angle);
                _stageCos[half + k] = c;
                _stagePosSin[half + k] = s;
                _stageNegSin[half + k] = -s;
            }
        }

        _halfFft = createHalfFft && size >= 4 ? new Radix2Fft(size >> 1, createHalfFft: false) : null;
    }

    public int Size => _size;

    public static int NextPowerOfTwo(int value)
    {
        if (value <= 2)
            return 2;
        return checked((int)BitOperations.RoundUpToPowerOf2((uint)value));
    }

    public void Forward(double[] real, double[] imag) => Transform(real, imag, inverse: false);

    public void Inverse(double[] real, double[] imag) => Transform(real, imag, inverse: true);

    /// <summary>
    /// Computes the purely real inverse FFT of a Hermitian-symmetric spectrum given its
    /// first <c>Size / 2 + 1</c> bins using a single half-size complex IFFT, writing the
    /// leading <paramref name="realOutput"/> samples.
    /// </summary>
    public void InverseHermitianReal(
        ReadOnlySpan<double> halfSpecReal,
        ReadOnlySpan<double> halfSpecImag,
        double[] scratchReal,
        double[] scratchImag,
        Span<double> realOutput)
    {
        int n = _size;
        int half = n >> 1;
        if (halfSpecReal.Length < half + 1 || halfSpecImag.Length < half + 1)
            throw new ArgumentException($"Hermitian spectrum buffers must have length >= {half + 1}.");
        if (scratchReal.Length < half || scratchImag.Length < half)
            throw new ArgumentException($"Scratch buffers must have length >= {half}.");
        if (realOutput.Length > n)
            throw new ArgumentException($"Output buffer length must be <= {n}.");

        if (n == 2)
        {
            if (realOutput.Length > 0)
                realOutput[0] = 0.5 * (halfSpecReal[0] + halfSpecReal[1]);
            if (realOutput.Length > 1)
                realOutput[1] = 0.5 * (halfSpecReal[0] - halfSpecReal[1]);
            return;
        }

        ref double cosRef = ref MemoryMarshal.GetArrayDataReference(_stageCos);
        ref double sinRef = ref MemoryMarshal.GetArrayDataReference(_stagePosSin);
        ref double sRealRef = ref MemoryMarshal.GetArrayDataReference(scratchReal);
        ref double sImagRef = ref MemoryMarshal.GetArrayDataReference(scratchImag);
        ref double hRealRef = ref MemoryMarshal.GetReference(halfSpecReal);
        ref double hImagRef = ref MemoryMarshal.GetReference(halfSpecImag);

        for (int m = 0; m < half; m++)
        {
            int mirror = half - m;
            double hr = Unsafe.Add(ref hRealRef, m);
            double hi = Unsafe.Add(ref hImagRef, m);
            double mr = Unsafe.Add(ref hRealRef, mirror);
            double mi = Unsafe.Add(ref hImagRef, mirror);

            double er = 0.5 * (hr + mr);
            double ei = 0.5 * (hi - mi);
            double dr = 0.5 * (hr - mr);
            double di = 0.5 * (hi + mi);

            double c = Unsafe.Add(ref cosRef, half + m);
            double s = Unsafe.Add(ref sinRef, half + m);
            Unsafe.Add(ref sRealRef, m) = er - dr * s - di * c;
            Unsafe.Add(ref sImagRef, m) = ei + dr * c - di * s;
        }

        _halfFft!.Inverse(scratchReal, scratchImag);

        int pairs = realOutput.Length >> 1;
        for (int j = 0; j < pairs; j++)
        {
            int dst = j << 1;
            realOutput[dst] = Unsafe.Add(ref sRealRef, j);
            realOutput[dst + 1] = Unsafe.Add(ref sImagRef, j);
        }
        if ((realOutput.Length & 1) != 0)
            realOutput[^1] = Unsafe.Add(ref sRealRef, pairs);
    }

    private void Transform(double[] real, double[] imag, bool inverse)
    {
        int n = _size;
        if (real.Length < n || imag.Length < n)
            throw new ArgumentException($"FFT buffers must have length >= {n}.");

        ref double realRef = ref MemoryMarshal.GetArrayDataReference(real);
        ref double imagRef = ref MemoryMarshal.GetArrayDataReference(imag);

        int[] swapLeft = _swapLeft;
        int[] swapRight = _swapRight;
        for (int s = 0; s < swapLeft.Length; s++)
        {
            int i = swapLeft[s];
            int j = swapRight[s];
            (Unsafe.Add(ref realRef, i), Unsafe.Add(ref realRef, j)) = (Unsafe.Add(ref realRef, j), Unsafe.Add(ref realRef, i));
            (Unsafe.Add(ref imagRef, i), Unsafe.Add(ref imagRef, j)) = (Unsafe.Add(ref imagRef, j), Unsafe.Add(ref imagRef, i));
        }

        // Stage len = 2 (twiddle = (1, 0), multiply-free).
        for (int start = 0; start < n; start += 2)
        {
            double r0 = Unsafe.Add(ref realRef, start);
            double r1 = Unsafe.Add(ref realRef, start + 1);
            double i0 = Unsafe.Add(ref imagRef, start);
            double i1 = Unsafe.Add(ref imagRef, start + 1);
            Unsafe.Add(ref realRef, start) = r0 + r1;
            Unsafe.Add(ref realRef, start + 1) = r0 - r1;
            Unsafe.Add(ref imagRef, start) = i0 + i1;
            Unsafe.Add(ref imagRef, start + 1) = i0 - i1;
        }

        // Stage len = 4 (twiddles = (1, 0) and (0, ±1), multiply-free).
        if (n >= 4)
        {
            if (inverse)
            {
                for (int start = 0; start < n; start += 4)
                {
                    double r0 = Unsafe.Add(ref realRef, start);
                    double r1 = Unsafe.Add(ref realRef, start + 1);
                    double r2 = Unsafe.Add(ref realRef, start + 2);
                    double r3 = Unsafe.Add(ref realRef, start + 3);
                    double i0 = Unsafe.Add(ref imagRef, start);
                    double i1 = Unsafe.Add(ref imagRef, start + 1);
                    double i2 = Unsafe.Add(ref imagRef, start + 2);
                    double i3 = Unsafe.Add(ref imagRef, start + 3);

                    Unsafe.Add(ref realRef, start) = r0 + r2;
                    Unsafe.Add(ref imagRef, start) = i0 + i2;
                    Unsafe.Add(ref realRef, start + 2) = r0 - r2;
                    Unsafe.Add(ref imagRef, start + 2) = i0 - i2;

                    Unsafe.Add(ref realRef, start + 1) = r1 - i3;
                    Unsafe.Add(ref imagRef, start + 1) = i1 + r3;
                    Unsafe.Add(ref realRef, start + 3) = r1 + i3;
                    Unsafe.Add(ref imagRef, start + 3) = i1 - r3;
                }
            }
            else
            {
                for (int start = 0; start < n; start += 4)
                {
                    double r0 = Unsafe.Add(ref realRef, start);
                    double r1 = Unsafe.Add(ref realRef, start + 1);
                    double r2 = Unsafe.Add(ref realRef, start + 2);
                    double r3 = Unsafe.Add(ref realRef, start + 3);
                    double i0 = Unsafe.Add(ref imagRef, start);
                    double i1 = Unsafe.Add(ref imagRef, start + 1);
                    double i2 = Unsafe.Add(ref imagRef, start + 2);
                    double i3 = Unsafe.Add(ref imagRef, start + 3);

                    Unsafe.Add(ref realRef, start) = r0 + r2;
                    Unsafe.Add(ref imagRef, start) = i0 + i2;
                    Unsafe.Add(ref realRef, start + 2) = r0 - r2;
                    Unsafe.Add(ref imagRef, start + 2) = i0 - i2;

                    Unsafe.Add(ref realRef, start + 1) = r1 + i3;
                    Unsafe.Add(ref imagRef, start + 1) = i1 - r3;
                    Unsafe.Add(ref realRef, start + 3) = r1 - i3;
                    Unsafe.Add(ref imagRef, start + 3) = i1 + r3;
                }
            }
        }

        double[] stageCos = _stageCos;
        double[] stageSin = inverse ? _stagePosSin : _stageNegSin;
        ref double cosBase = ref MemoryMarshal.GetArrayDataReference(stageCos);
        ref double sinBase = ref MemoryMarshal.GetArrayDataReference(stageSin);
        int vecCount = Vector<double>.Count;

        for (int len = 8; len <= n; len <<= 1)
        {
            int half = len >> 1;
            ref double stageCosRef = ref Unsafe.Add(ref cosBase, half);
            ref double stageSinRef = ref Unsafe.Add(ref sinBase, half);

            if (Vector.IsHardwareAccelerated && half >= vecCount)
            {
                for (int start = 0; start < n; start += len)
                {
                    for (int k = 0; k < half; k += vecCount)
                    {
                        Vector<double> wr = Vector.LoadUnsafe(ref stageCosRef, (nuint)k);
                        Vector<double> wi = Vector.LoadUnsafe(ref stageSinRef, (nuint)k);
                        int even = start + k;
                        int odd = even + half;
                        Vector<double> or = Vector.LoadUnsafe(ref realRef, (nuint)odd);
                        Vector<double> oi = Vector.LoadUnsafe(ref imagRef, (nuint)odd);
                        Vector<double> er = Vector.LoadUnsafe(ref realRef, (nuint)even);
                        Vector<double> ei = Vector.LoadUnsafe(ref imagRef, (nuint)even);

                        Vector<double> tr = or * wr - oi * wi;
                        Vector<double> ti = or * wi + oi * wr;
                        Vector.StoreUnsafe(er + tr, ref realRef, (nuint)even);
                        Vector.StoreUnsafe(ei + ti, ref imagRef, (nuint)even);
                        Vector.StoreUnsafe(er - tr, ref realRef, (nuint)odd);
                        Vector.StoreUnsafe(ei - ti, ref imagRef, (nuint)odd);
                    }
                }
            }
            else
            {
                for (int start = 0; start < n; start += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        double wr = Unsafe.Add(ref stageCosRef, k);
                        double wi = Unsafe.Add(ref stageSinRef, k);
                        int even = start + k;
                        int odd = even + half;
                        double or = Unsafe.Add(ref realRef, odd);
                        double oi = Unsafe.Add(ref imagRef, odd);
                        double tr = or * wr - oi * wi;
                        double ti = or * wi + oi * wr;

                        double er = Unsafe.Add(ref realRef, even);
                        double ei = Unsafe.Add(ref imagRef, even);
                        Unsafe.Add(ref realRef, even) = er + tr;
                        Unsafe.Add(ref imagRef, even) = ei + ti;
                        Unsafe.Add(ref realRef, odd) = er - tr;
                        Unsafe.Add(ref imagRef, odd) = ei - ti;
                    }
                }
            }
        }

        if (!inverse)
            return;

        double invN = 1.0 / n;
        int idx = 0;
        if (Vector.IsHardwareAccelerated && n >= vecCount)
        {
            Vector<double> vInvN = new(invN);
            for (; idx <= n - vecCount; idx += vecCount)
            {
                Vector.StoreUnsafe(Vector.LoadUnsafe(ref realRef, (nuint)idx) * vInvN, ref realRef, (nuint)idx);
                Vector.StoreUnsafe(Vector.LoadUnsafe(ref imagRef, (nuint)idx) * vInvN, ref imagRef, (nuint)idx);
            }
        }
        for (; idx < n; idx++)
        {
            Unsafe.Add(ref realRef, idx) *= invN;
            Unsafe.Add(ref imagRef, idx) *= invN;
        }
    }
}
