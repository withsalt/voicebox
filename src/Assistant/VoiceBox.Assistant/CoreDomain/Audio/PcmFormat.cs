namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>PCM 音频格式值类型与饱和安全的毫秒/样本数换算原语。</summary>
internal readonly record struct PcmFormat(int SampleRate, int Channels)
{
    public bool IsValid => SampleRate > 0 && Channels > 0;

    public long SamplesFromMilliseconds(int milliseconds) => SamplesFromMilliseconds(milliseconds, SampleRate, Channels);

    public int SamplesFromMillisecondsToInt32(int milliseconds) => SamplesFromMillisecondsToInt32(milliseconds, SampleRate, Channels);

    public double SamplesToMilliseconds(long samples) => samples <= 0 || !IsValid ? 0d : samples * 1000d / SampleRate / Channels;

    public static long SamplesFromMilliseconds(int milliseconds, int sampleRate, int channels)
    {
        if (milliseconds <= 0 || sampleRate <= 0 || channels <= 0)
            return 0L;

        Int128 samples = (Int128)milliseconds * sampleRate * channels / 1000;
        return samples >= long.MaxValue ? long.MaxValue : (long)samples;
    }

    public static int SamplesFromMillisecondsToInt32(int milliseconds, int sampleRate, int channels)
    {
        long samples = SamplesFromMilliseconds(milliseconds, sampleRate, channels);
        return samples >= int.MaxValue ? int.MaxValue : (int)samples;
    }
}
