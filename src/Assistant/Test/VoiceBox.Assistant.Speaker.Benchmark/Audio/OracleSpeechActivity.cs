namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal readonly record struct OracleSpeechActivity(
    bool Available,
    bool Eligible,
    long FirstSpeechSample,
    long EligibleOnsetSample,
    long LastSpeechSampleExclusive,
    int ActiveDurationMs,
    double ThresholdRms)
{
    public static OracleSpeechActivity Unavailable => new(false, false, -1, -1, -1, 0, 0);

    private const int FrameMs = 20;
    private const int MaximumGapMs = 100;
    private const double AbsoluteFloorRms = 0.0005;
    private const double RelativeFloor = 0.03;

    public static OracleSpeechActivity Analyze(ReadOnlySpan<float> samples, int sampleRate, int startupGuardMs, int minimumSpeechMs)
    {
        if (samples.IsEmpty || sampleRate <= 0)
            return Unavailable;

        ComputeActivityFrames(samples, sampleRate, out int frameSamples, out bool[] active, out double threshold);

        int minimumFrames = Math.Max(1, (minimumSpeechMs + FrameMs - 1) / FrameMs);
        int guardFrame = startupGuardMs <= 0 ? 0 : (startupGuardMs - 1) / FrameMs + 1;
        int firstSpeech = -1;
        int eligible = -1;
        int lastSpeech = -1;
        int activeFrames = 0;

        for (int start = 0; start < active.Length;)
        {
            if (!active[start])
            {
                start++;
                continue;
            }

            int end = start + 1;
            while (end < active.Length && active[end])
                end++;

            if (firstSpeech < 0)
                firstSpeech = start;
            lastSpeech = end;
            activeFrames += end - start;

            int eligibleStart = Math.Max(start, guardFrame);
            if (eligible < 0 && end - eligibleStart >= minimumFrames)
                eligible = eligibleStart;

            start = end;
        }

        return new OracleSpeechActivity(
            Available: true,
            Eligible: eligible >= 0,
            FirstSpeechSample: firstSpeech >= 0 ? (long)firstSpeech * frameSamples : -1,
            EligibleOnsetSample: eligible >= 0 ? (long)eligible * frameSamples : -1,
            LastSpeechSampleExclusive: lastSpeech >= 0 ? Math.Min(samples.Length, (long)lastSpeech * frameSamples) : -1,
            ActiveDurationMs: activeFrames * FrameMs,
            ThresholdRms: threshold);
    }

    public static double ActiveSpeechLevel(ReadOnlySpan<float> samples, int sampleRate)
    {
        if (samples.IsEmpty || sampleRate <= 0)
            return 0;

        ComputeActivityFrames(samples, sampleRate, out int frameSamples, out bool[] active, out _);
        double energy = 0;
        long counted = 0;
        for (int frame = 0; frame < active.Length; frame++)
        {
            if (!active[frame])
                continue;
            int start = frame * frameSamples;
            int count = Math.Min(frameSamples, samples.Length - start);
            for (int i = 0; i < count; i++)
            {
                double v = samples[start + i];
                energy += v * v;
            }
            counted += count;
        }
        return counted > 0 ? Math.Sqrt(energy / counted) : 0;
    }

    public static double ComputeRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return 0;
        double energy = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            double v = samples[i];
            energy += v * v;
        }
        return Math.Sqrt(energy / samples.Length);
    }

    private static void ComputeActivityFrames(ReadOnlySpan<float> samples, int sampleRate, out int frameSamples, out bool[] active, out double threshold)
    {
        frameSamples = Math.Max(1, sampleRate * FrameMs / 1000);
        int frameCount = (samples.Length + frameSamples - 1) / frameSamples;
        var rms = new double[frameCount];
        double maximum = 0;
        for (int frame = 0; frame < frameCount; frame++)
        {
            int start = frame * frameSamples;
            int count = Math.Min(frameSamples, samples.Length - start);
            double energy = 0;
            for (int i = 0; i < count; i++)
            {
                double value = samples[start + i];
                energy += value * value;
            }
            rms[frame] = count > 0 ? Math.Sqrt(energy / count) : 0;
            maximum = Math.Max(maximum, rms[frame]);
        }

        threshold = Math.Max(AbsoluteFloorRms, maximum * RelativeFloor);
        active = new bool[frameCount];
        for (int i = 0; i < frameCount; i++)
            active[i] = rms[i] >= threshold;
        FillShortGaps(active, Math.Max(1, MaximumGapMs / FrameMs));
    }

    private static void FillShortGaps(bool[] active, int maximumGapFrames)
    {
        int previousActive = -1;
        for (int i = 0; i < active.Length; i++)
        {
            if (!active[i])
                continue;
            if (previousActive >= 0)
            {
                int gap = i - previousActive - 1;
                if (gap > 0 && gap <= maximumGapFrames)
                {
                    for (int j = previousActive + 1; j < i; j++)
                        active[j] = true;
                }
            }
            previousActive = i;
        }
    }
}
