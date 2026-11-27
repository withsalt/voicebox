namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

internal static class DspHopMath
{
    public static double Rms(ReadOnlySpan<float> samples)
    {
        double num = 0.0;
        for (int i = 0; i < samples.Length; i++)
        {
            num += (double)(samples[i] * samples[i]);
        }
        return Math.Sqrt(num / (double)samples.Length);
    }

    /// <summary>
    /// Computes both hop RMS values and their normalized correlation in one pass over the
    /// pair, replacing three separate traversals. Each accumulator keeps the exact
    /// expression and ascending summation order of the loop it came from, so all three
    /// results are bit-identical to <see cref="Rms"/>/<see cref="Correlation"/>.
    /// </summary>
    /// <remarks>
    /// The RMS and correlation energies are deliberately accumulated separately: RMS
    /// rounds each square to float before widening, while correlation multiplies in
    /// double. Sharing one accumulator would shift results by a rounding step.
    /// </remarks>
    public static void RmsPairWithCorrelation(ReadOnlySpan<float> left, ReadOnlySpan<float> right, out double leftRms, out double rightRms, out double correlation)
    {
        int count = left.Length;
        if (right.Length != count)
            throw new ArgumentException("Hop spans must have equal length.", nameof(right));

        double leftRmsEnergy = 0;
        double rightRmsEnergy = 0;
        double leftEnergy = 0;
        double rightEnergy = 0;
        double dot = 0;
        for (int i = 0; i < count; i++)
        {
            float leftSample = left[i];
            float rightSample = right[i];
            leftRmsEnergy += (double)(leftSample * leftSample);
            rightRmsEnergy += (double)(rightSample * rightSample);
            double a = leftSample;
            double b = rightSample;
            leftEnergy += a * a;
            rightEnergy += b * b;
            dot += a * b;
        }

        leftRms = Math.Sqrt(leftRmsEnergy / count);
        rightRms = Math.Sqrt(rightRmsEnergy / count);
        double denominator = Math.Sqrt(leftEnergy * rightEnergy);
        correlation = count > 0 && denominator > 1e-12 ? Math.Clamp(dot / denominator, -1.0, 1.0) : 0;
    }

    public static double Correlation(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        int count = Math.Min(left.Length, right.Length);
        if (count <= 0)
            return 0;

        double leftEnergy = 0;
        double rightEnergy = 0;
        double dot = 0;
        for (int i = 0; i < count; i++)
        {
            double a = left[i];
            double b = right[i];
            leftEnergy += a * a;
            rightEnergy += b * b;
            dot += a * b;
        }

        double denominator = Math.Sqrt(leftEnergy * rightEnergy);
        return denominator > 1e-12 ? Math.Clamp(dot / denominator, -1.0, 1.0) : 0;
    }
}
