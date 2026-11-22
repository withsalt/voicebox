using System.Numerics;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Small real DFT/FFT used by the 400-point GRE-Net analysis window.
/// Uses a zero-allocation mixed-radix (8 x 5 x 5 on half-size 200-point complex FFT) fast path for
/// 400-point frames (~3.5 KB twiddle tables, keeping L2 cache free for ONNX) with a general SIMD
/// fallback for any other even transform length.
/// </summary>
internal sealed class RealDft
{
    private const int FastSize = 400;
    private const int FastHalfSize = FastSize / 2;
    private const float Sqrt1_2 = 0.7071067811865475244f;
    private const float C5_1 = 0.3090169943749474241f;
    private const float S5_1 = 0.9510565162951535721f;
    private const float C5_2 = -0.8090169943749474241f;
    private const float S5_2 = 0.5877852522924731292f;

    private readonly int _size;
    private readonly int _binCount;
    private readonly bool _useFast400;
    private readonly float[]? _cos;
    private readonly float[]? _sin;
    private readonly float[]? _unpackCos;
    private readonly float[]? _unpackSin;
    private readonly float[]? _tw2Re;
    private readonly float[]? _tw2Im;
    private readonly float[]? _tw3Re;
    private readonly float[]? _tw3Im;
    private readonly float[]? _bufARe;
    private readonly float[]? _bufAIm;
    private readonly float[]? _bufBRe;
    private readonly float[]? _bufBIm;

    public RealDft(int size)
    {
        if (size <= 0 || (size & 1) != 0)
        {
            throw new ArgumentException("FFT size must be a positive even number.", nameof(size));
        }

        _size = size;
        _binCount = size / 2 + 1;
        if (size == FastSize)
        {
            _useFast400 = true;
            _unpackCos = new float[FastHalfSize / 2 + 1];
            _unpackSin = new float[FastHalfSize / 2 + 1];
            for (int k = 0; k <= FastHalfSize / 2; k++)
            {
                double angle = 2.0 * Math.PI * k / FastSize;
                _unpackCos[k] = (float)Math.Cos(angle);
                _unpackSin[k] = (float)Math.Sin(angle);
            }

            _tw2Re = new float[8 * 4];
            _tw2Im = new float[8 * 4];
            for (int j = 0; j < 8; j++)
            {
                for (int r = 1; r <= 4; r++)
                {
                    double angle = -2.0 * Math.PI * r * j / 40.0;
                    _tw2Re[j * 4 + (r - 1)] = (float)Math.Cos(angle);
                    _tw2Im[j * 4 + (r - 1)] = (float)Math.Sin(angle);
                }
            }

            _tw3Re = new float[40 * 4];
            _tw3Im = new float[40 * 4];
            for (int j = 0; j < 40; j++)
            {
                for (int r = 1; r <= 4; r++)
                {
                    double angle = -2.0 * Math.PI * r * j / 200.0;
                    _tw3Re[j * 4 + (r - 1)] = (float)Math.Cos(angle);
                    _tw3Im[j * 4 + (r - 1)] = (float)Math.Sin(angle);
                }
            }

            _bufARe = new float[FastHalfSize];
            _bufAIm = new float[FastHalfSize];
            _bufBRe = new float[FastHalfSize];
            _bufBIm = new float[FastHalfSize];
            return;
        }

        _cos = new float[_binCount * size];
        _sin = new float[_binCount * size];
        double step = 2.0 * Math.PI / size;
        for (int k = 0; k < _binCount; k++)
        {
            int offset = k * size;
            for (int i = 0; i < size; i++)
            {
                double angle = step * k * i;
                _cos[offset + i] = (float)Math.Cos(angle);
                _sin[offset + i] = (float)Math.Sin(angle);
            }
        }
    }

    public int BinCount => _binCount;

    public void Forward(ReadOnlySpan<float> frame, Span<float> real, Span<float> imaginary)
    {
        if (frame.Length != _size || real.Length != _binCount || imaginary.Length != _binCount)
        {
            throw new ArgumentException("Unexpected DFT buffer length.");
        }

        if (_useFast400)
        {
            Forward400(frame, real, imaginary);
            return;
        }

        float[] cos = _cos!;
        float[] sin = _sin!;
        int vectorSize = Vector<float>.Count;
        for (int k = 0; k < _binCount; k++)
        {
            int offset = k * _size;
            Vector<float> vectorReal = Vector<float>.Zero;
            Vector<float> vectorImaginary = Vector<float>.Zero;
            int i = 0;
            for (; i <= _size - vectorSize; i += vectorSize)
            {
                Vector<float> samples = new(frame.Slice(i, vectorSize));
                Vector<float> cosines = new(cos, offset + i);
                Vector<float> sines = new(sin, offset + i);
                vectorReal += samples * cosines;
                vectorImaginary -= samples * sines;
            }

            float sumReal = 0f;
            float sumImaginary = 0f;
            for (int lane = 0; lane < vectorSize; lane++)
            {
                sumReal += vectorReal[lane];
                sumImaginary += vectorImaginary[lane];
            }

            for (; i < _size; i++)
            {
                float sample = frame[i];
                sumReal += sample * cos[offset + i];
                sumImaginary -= sample * sin[offset + i];
            }

            real[k] = sumReal;
            imaginary[k] = sumImaginary;
        }
    }

    public void Inverse(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, Span<float> frame)
    {
        if (real.Length != _binCount || imaginary.Length != _binCount || frame.Length != _size)
        {
            throw new ArgumentException("Unexpected inverse DFT buffer length.");
        }

        if (_useFast400)
        {
            Inverse400(real, imaginary, frame);
            return;
        }

        float[] cos = _cos!;
        float[] sin = _sin!;
        int nyquist = _size / 2;
        int vectorSize = Vector<float>.Count;
        frame.Fill(real[0]);
        for (int k = 1; k < nyquist; k++)
        {
            int offset = k * _size;
            Vector<float> realPart = new(real[k] * 2f);
            Vector<float> imaginaryPart = new(imaginary[k] * -2f);
            int i = 0;
            for (; i <= _size - vectorSize; i += vectorSize)
            {
                Vector<float> values = new(frame.Slice(i, vectorSize));
                Vector<float> cosines = new(cos, offset + i);
                Vector<float> sines = new(sin, offset + i);
                (values + realPart * cosines + imaginaryPart * sines).CopyTo(frame.Slice(i, vectorSize));
            }

            for (; i < _size; i++)
            {
                frame[i] += 2f * (real[k] * cos[offset + i] - imaginary[k] * sin[offset + i]);
            }
        }

        int nyquistOffset = nyquist * _size;
        for (int i = 0; i < _size; i++)
        {
            frame[i] = (frame[i] + real[nyquist] * cos[nyquistOffset + i]) / _size;
        }
    }

    private void Forward400(ReadOnlySpan<float> frame, Span<float> real, Span<float> imaginary)
    {
        float[] aRe = _bufARe!;
        float[] aIm = _bufAIm!;
        float[] zRe = _bufBRe!;
        float[] zIm = _bufBIm!;
        float[] unpackCos = _unpackCos!;
        float[] unpackSin = _unpackSin!;

        for (int i = 0; i < FastHalfSize; i++)
        {
            aRe[i] = frame[2 * i];
            aIm[i] = frame[2 * i + 1];
        }

        Fft200Forward(aRe, aIm, zRe, zIm);
        real[0] = zRe[0] + zIm[0];
        imaginary[0] = 0f;
        real[FastHalfSize] = zRe[0] - zIm[0];
        imaginary[FastHalfSize] = 0f;

        const int quarter = FastHalfSize / 2;
        for (int k = 1; k < quarter; k++)
        {
            int mk = FastHalfSize - k;
            float zkr = zRe[k], zki = zIm[k];
            float zmr = zRe[mk], zmi = zIm[mk];
            float er = 0.5f * (zkr + zmr);
            float ei = 0.5f * (zki - zmi);
            float oddR = 0.5f * (zki + zmi);
            float oddI = 0.5f * (zmr - zkr);
            float c = unpackCos[k], s = unpackSin[k];
            float tr = oddR * c + oddI * s;
            float ti = oddI * c - oddR * s;
            real[k] = er + tr;
            imaginary[k] = ei + ti;
            real[mk] = er - tr;
            imaginary[mk] = ti - ei;
        }

        real[quarter] = zRe[quarter];
        imaginary[quarter] = -zIm[quarter];
    }

    private void Inverse400(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, Span<float> frame)
    {
        float[] aRe = _bufARe!;
        float[] aIm = _bufAIm!;
        float[] zRe = _bufBRe!;
        float[] zIm = _bufBIm!;
        float[] unpackCos = _unpackCos!;
        float[] unpackSin = _unpackSin!;

        // Pack and conjugate so the inverse reuses Fft200Forward directly.
        aRe[0] = 0.5f * (real[0] + real[FastHalfSize]);
        aIm[0] = -0.5f * (real[0] - real[FastHalfSize]);

        const int quarter = FastHalfSize / 2;
        for (int k = 1; k < quarter; k++)
        {
            int mk = FastHalfSize - k;
            float xkr = real[k], xki = imaginary[k];
            float xmr = real[mk], xmi = imaginary[mk];
            float er = 0.5f * (xkr + xmr);
            float ei = 0.5f * (xki - xmi);
            float tr = 0.5f * (xkr - xmr);
            float ti = 0.5f * (xki + xmi);
            float c = unpackCos[k], s = unpackSin[k];
            float oddR = tr * c - ti * s;
            float oddI = tr * s + ti * c;
            aRe[k] = er - oddI;
            aIm[k] = -(ei + oddR);
            aRe[mk] = er + oddI;
            aIm[mk] = ei - oddR;
        }

        aRe[quarter] = real[quarter];
        aIm[quarter] = imaginary[quarter];

        Fft200Forward(aRe, aIm, zRe, zIm);
        const float invHalf = 1f / FastHalfSize;
        for (int i = 0; i < FastHalfSize; i++)
        {
            frame[2 * i] = zRe[i] * invHalf;
            frame[2 * i + 1] = -zIm[i] * invHalf;
        }
    }

    private void Fft200Forward(float[] aRe, float[] aIm, float[] bRe, float[] bIm)
    {
        // Stage 1: Radix-8 Stockham (m = 1, q = 25), A -> B.
        for (int k = 0; k < 25; k++)
        {
            float r0 = aRe[k], i0 = aIm[k];
            float r1 = aRe[k + 25], i1 = aIm[k + 25];
            float r2 = aRe[k + 50], i2 = aIm[k + 50];
            float r3 = aRe[k + 75], i3 = aIm[k + 75];
            float r4 = aRe[k + 100], i4 = aIm[k + 100];
            float r5 = aRe[k + 125], i5 = aIm[k + 125];
            float r6 = aRe[k + 150], i6 = aIm[k + 150];
            float r7 = aRe[k + 175], i7 = aIm[k + 175];

            float e0r = r0 + r4, e0i = i0 + i4;
            float e1r = r0 - r4, e1i = i0 - i4;
            float e2r = r2 + r6, e2i = i2 + i6;
            float e3r = r2 - r6, e3i = i2 - i6;

            float g0r = e0r + e2r, g0i = e0i + e2i;
            float g2r = e0r - e2r, g2i = e0i - e2i;
            float g1r = e1r + e3i, g1i = e1i - e3r;
            float g3r = e1r - e3i, g3i = e1i + e3r;

            float o0r = r1 + r5, o0i = i1 + i5;
            float o1r = r1 - r5, o1i = i1 - i5;
            float o2r = r3 + r7, o2i = i3 + i7;
            float o3r = r3 - r7, o3i = i3 - i7;

            float h0r = o0r + o2r, h0i = o0i + o2i;
            float h2r = o0r - o2r, h2i = o0i - o2i;
            float h1r = o1r + o3i, h1i = o1i - o3r;
            float h3r = o1r - o3i, h3i = o1i + o3r;

            float t1r = (h1r + h1i) * Sqrt1_2, t1i = (h1i - h1r) * Sqrt1_2;
            float t2r = h2i, t2i = -h2r;
            float t3r = (h3i - h3r) * Sqrt1_2, t3i = (-h3r - h3i) * Sqrt1_2;

            int o = k * 8;
            bRe[o] = g0r + h0r;
            bIm[o] = g0i + h0i;
            bRe[o + 1] = g1r + t1r;
            bIm[o + 1] = g1i + t1i;
            bRe[o + 2] = g2r + t2r;
            bIm[o + 2] = g2i + t2i;
            bRe[o + 3] = g3r + t3r;
            bIm[o + 3] = g3i + t3i;
            bRe[o + 4] = g0r - h0r;
            bIm[o + 4] = g0i - h0i;
            bRe[o + 5] = g1r - t1r;
            bIm[o + 5] = g1i - t1i;
            bRe[o + 6] = g2r - t2r;
            bIm[o + 6] = g2i - t2i;
            bRe[o + 7] = g3r - t3r;
            bIm[o + 7] = g3i - t3i;
        }

        // Stage 2: Radix-5 Stockham (m = 8, q = 5), B -> A.
        Radix5Stage(bRe, bIm, aRe, aIm, m: 8, q: 5, _tw2Re!, _tw2Im!);
        // Stage 3: Radix-5 Stockham (m = 40, q = 1), A -> B.
        Radix5Stage(aRe, aIm, bRe, bIm, m: 40, q: 1, _tw3Re!, _tw3Im!);
    }

    private static void Radix5Stage(float[] inRe, float[] inIm, float[] outRe, float[] outIm, int m, int q, float[] twRe, float[] twIm)
    {
        int qm = q * m;
        int outStride = 5 * m;
        for (int k = 0; k < q; k++)
        {
            int inBase = k * m;
            int outBase = k * outStride;
            for (int j = 0; j < m; j++)
            {
                int i0 = inBase + j;
                float r0 = inRe[i0], im0 = inIm[i0];
                int tOff = j * 4;

                int i1 = i0 + qm;
                float u1r = inRe[i1], u1i = inIm[i1];
                float w1r = twRe[tOff], w1i = twIm[tOff];
                float r1 = u1r * w1r - u1i * w1i, im1 = u1r * w1i + u1i * w1r;

                int i2 = i1 + qm;
                float u2r = inRe[i2], u2i = inIm[i2];
                float w2r = twRe[tOff + 1], w2i = twIm[tOff + 1];
                float r2 = u2r * w2r - u2i * w2i, im2 = u2r * w2i + u2i * w2r;

                int i3 = i2 + qm;
                float u3r = inRe[i3], u3i = inIm[i3];
                float w3r = twRe[tOff + 2], w3i = twIm[tOff + 2];
                float r3 = u3r * w3r - u3i * w3i, im3 = u3r * w3i + u3i * w3r;

                int i4 = i3 + qm;
                float u4r = inRe[i4], u4i = inIm[i4];
                float w4r = twRe[tOff + 3], w4i = twIm[tOff + 3];
                float r4 = u4r * w4r - u4i * w4i, im4 = u4r * w4i + u4i * w4r;

                float s1r = r1 + r4, s1i = im1 + im4;
                float d1r = r1 - r4, d1i = im1 - im4;
                float s2r = r2 + r3, s2i = im2 + im3;
                float d2r = r2 - r3, d2i = im2 - im3;

                int o0 = outBase + j;
                outRe[o0] = r0 + s1r + s2r;
                outIm[o0] = im0 + s1i + s2i;

                float m1r = r0 + C5_1 * s1r + C5_2 * s2r;
                float m1i = im0 + C5_1 * s1i + C5_2 * s2i;
                float n1r = S5_1 * d1i + S5_2 * d2i;
                float n1i = -(S5_1 * d1r + S5_2 * d2r);

                outRe[o0 + m] = m1r + n1r;
                outIm[o0 + m] = m1i + n1i;
                outRe[o0 + 4 * m] = m1r - n1r;
                outIm[o0 + 4 * m] = m1i - n1i;

                float m2r = r0 + C5_2 * s1r + C5_1 * s2r;
                float m2i = im0 + C5_2 * s1i + C5_1 * s2i;
                float n2r = S5_2 * d1i - S5_1 * d2i;
                float n2i = -(S5_2 * d1r - S5_1 * d2r);

                outRe[o0 + 2 * m] = m2r + n2r;
                outIm[o0 + 2 * m] = m2i + n2i;
                outRe[o0 + 3 * m] = m2r - n2r;
                outIm[o0 + 3 * m] = m2i - n2i;
            }
        }
    }
}
