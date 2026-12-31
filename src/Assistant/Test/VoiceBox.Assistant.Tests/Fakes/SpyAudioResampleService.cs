using VoiceBox.Audio.Common.Resampling.Service;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class SpyAudioResampleService : IAudioResampleService
{
    private readonly AudioResampleService _inner;

    public SpyAudioResampleService(int targetSampleRate, int targetChannels)
    {
        _inner = new AudioResampleService(new AudioResampleOptions
        {
            TargetSampleRate = targetSampleRate,
            TargetChannels = targetChannels,
        });
    }

    public int ResetCallCount { get; private set; }

    public int ConvertCallCount { get; private set; }

    public int FlushCallCount { get; private set; }

    public bool IsDisposed { get; private set; }

    public int TargetSampleRate => _inner.TargetSampleRate;

    public int TargetChannels => _inner.TargetChannels;

    public int Convert(ReadOnlySpan<float> samples, int sourceSampleRate, int sourceChannels, ref float[] output)
    {
        ConvertCallCount++;
        return _inner.Convert(samples, sourceSampleRate, sourceChannels, ref output);
    }

    public int Flush(ref float[] output)
    {
        FlushCallCount++;
        return _inner.Flush(ref output);
    }

    public float[] Convert(ReadOnlySpan<float> samples, int sourceSampleRate, int sourceChannels)
    {
        ConvertCallCount++;
        return _inner.Convert(samples, sourceSampleRate, sourceChannels);
    }

    public float[] Convert(ReadOnlySpan<float> samples)
    {
        ConvertCallCount++;
        return _inner.Convert(samples);
    }

    public float[] Flush()
    {
        FlushCallCount++;
        return _inner.Flush();
    }

    public void Reset()
    {
        ResetCallCount++;
        _inner.Reset();
    }

    public void Dispose()
    {
        IsDisposed = true;
        _inner.Dispose();
    }
}
