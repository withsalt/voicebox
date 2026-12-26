using System.Numerics;

namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal static class PartitionedFirConvolver
{
    public static float[] Convolve(ReadOnlySpan<float> signal, ReadOnlySpan<float> impulse)
    {
        if (signal.IsEmpty || impulse.IsEmpty)
            return [];
        if (impulse.Length == 1)
        {
            var scaled = new float[signal.Length];
            float gain = impulse[0];
            for (int i = 0; i < signal.Length; i++)
                scaled[i] = signal[i] * gain;
            return scaled;
        }

        int outLen = checked(signal.Length + impulse.Length - 1);
        int fftSize = NextPowerOfTwo(Math.Max(64, Math.Min(outLen, impulse.Length * 4)));
        if (fftSize >= outLen)
            return ConvolveSingleFft(signal, impulse, NextPowerOfTwo(outLen));

        // Overlap-add FFT convolution for arbitrary long signals & RIRs.
        int blockSize = Math.Max(64, fftSize - impulse.Length + 1);
        if (blockSize < 64)
        {
            fftSize = NextPowerOfTwo(impulse.Length * 2);
            blockSize = fftSize - impulse.Length + 1;
        }

        var hFreq = new Complex[fftSize];
        for (int i = 0; i < impulse.Length; i++)
            hFreq[i] = new Complex(impulse[i], 0);
        FftInPlace(hFreq, inverse: false);

        var output = new float[outLen];
        var block = new Complex[fftSize];
        for (int offset = 0; offset < signal.Length; offset += blockSize)
        {
            Array.Clear(block);
            int take = Math.Min(blockSize, signal.Length - offset);
            for (int i = 0; i < take; i++)
                block[i] = new Complex(signal[offset + i], 0);
            FftInPlace(block, inverse: false);
            for (int i = 0; i < fftSize; i++)
                block[i] *= hFreq[i];
            FftInPlace(block, inverse: true);

            int copyLen = Math.Min(fftSize, outLen - offset);
            for (int i = 0; i < copyLen; i++)
                output[offset + i] += (float)block[i].Real;
        }

        return output;
    }

    private static float[] ConvolveSingleFft(ReadOnlySpan<float> signal, ReadOnlySpan<float> impulse, int fftSize)
    {
        var a = new Complex[fftSize];
        var b = new Complex[fftSize];
        for (int i = 0; i < signal.Length; i++)
            a[i] = new Complex(signal[i], 0);
        for (int i = 0; i < impulse.Length; i++)
            b[i] = new Complex(impulse[i], 0);

        FftInPlace(a, inverse: false);
        FftInPlace(b, inverse: false);
        for (int i = 0; i < fftSize; i++)
            a[i] *= b[i];
        FftInPlace(a, inverse: true);

        int outLen = signal.Length + impulse.Length - 1;
        var output = new float[outLen];
        for (int i = 0; i < outLen; i++)
            output[i] = (float)a[i].Real;
        return output;
    }

    private static int NextPowerOfTwo(int value)
    {
        int n = 1;
        while (n < value)
            n <<= 1;
        return n;
    }

    private static void FftInPlace(Complex[] buffer, bool inverse)
    {
        int n = buffer.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
                (buffer[i], buffer[j]) = (buffer[j], buffer[i]);
        }

        double sign = inverse ? 2.0 * Math.PI : -2.0 * Math.PI;
        for (int len = 2; len <= n; len <<= 1)
        {
            double angle = sign / len;
            var wLen = new Complex(Math.Cos(angle), Math.Sin(angle));
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                Complex w = Complex.One;
                for (int j = 0; j < half; j++)
                {
                    Complex u = buffer[i + j];
                    Complex v = buffer[i + j + half] * w;
                    buffer[i + j] = u + v;
                    buffer[i + j + half] = u - v;
                    w *= wLen;
                }
            }
        }

        if (inverse)
        {
            double invN = 1.0 / n;
            for (int i = 0; i < n; i++)
                buffer[i] *= invN;
        }
    }
}
