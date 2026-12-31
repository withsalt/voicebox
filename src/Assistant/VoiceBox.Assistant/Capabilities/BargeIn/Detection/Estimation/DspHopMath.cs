namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;

internal static class DspHopMath
{
    public static double Rms(ReadOnlySpan<float> samples)
    {
        double num = 0.0;
        for (int i = 0; i < samples.Length; i++)
            num += (double)(samples[i] * samples[i]);
        return Math.Sqrt(num / (double)samples.Length);
    }

    /// <summary>
    /// 单遍同时计算双路 RMS 与归一化相关系数，严格保留原有的 float 平方舍入与 double 累加顺序以保证比特级一致。
    /// </summary>
    public static void RmsPairWithCorrelation(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right,
        out double leftRms,
        out double rightRms,
        out double correlation)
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
