using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Speaker.Streaming.Internal;

/// <summary>
/// Per-stream causal state for <see cref="StreamingSpeakerService"/> holding the POH-pinned
/// double-buffered FIR model cache (90,960 floats) and the sub-step PCM frame tail for exact
/// zero-gap 20ms stepping without per-chunk cache copies.
/// </summary>
internal sealed class StreamingSpeakerState : IStreamingSpeakerState
{
    private const int InitialPcmCapacity = 4096;

    private readonly float[] _cacheA;
    private float[]? _cacheB;
    private bool _activeIsA = true;
    private float[] _pcmTail;
    private int _pcmCount;
    private bool _disposed;

    public StreamingSpeakerState(int cacheFloats, object? owner = null)
    {
        if (cacheFloats <= 0)
            throw new ArgumentOutOfRangeException(nameof(cacheFloats));
        CacheFloatCount = cacheFloats;
        Owner = owner;
        _cacheA = GC.AllocateArray<float>(cacheFloats, pinned: true);
        _pcmTail = new float[InitialPcmCapacity];
    }

    public int CacheFloatCount { get; }

    public int BufferedSampleCount => _pcmCount;

    internal object? Owner { get; }

    internal float[] CacheA => _cacheA;

    internal bool ActiveIsA => _activeIsA;

    internal float[] ActiveCache => _activeIsA ? _cacheA : _cacheB!;

    internal float[] InactiveCache => _activeIsA ? EnsureCacheB() : _cacheA;

    internal ReadOnlySpan<float> BufferedPcm => _pcmTail.AsSpan(0, _pcmCount);

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Array.Clear(_cacheA);
        _activeIsA = true;
        _pcmCount = 0;
    }

    internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    internal float[] EnsureCacheB() => _cacheB ??= GC.AllocateUninitializedArray<float>(CacheFloatCount, pinned: true);

    internal void SwapCache() => _activeIsA = !_activeIsA;

    internal void AppendPcm(ReadOnlySpan<float> samples)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (samples.IsEmpty)
            return;

        int required = checked(_pcmCount + samples.Length);
        if (required > _pcmTail.Length)
        {
            int newCap = Math.Max(_pcmTail.Length * 2, required);
            Array.Resize(ref _pcmTail, newCap);
        }

        samples.CopyTo(_pcmTail.AsSpan(_pcmCount, samples.Length));
        _pcmCount = required;
    }

    internal void RestoreBufferedSampleCount(int previousCount)
    {
        if (previousCount >= 0 && previousCount <= _pcmCount)
            _pcmCount = previousCount;
    }

    /// <summary>Advances the buffered PCM tail after consuming <paramref name="steps"/> 20ms steps (320 samples/step).</summary>
    internal void ConsumeSteps(int steps)
    {
        if (steps <= 0)
            return;
        int consumed = checked(steps * StatelessKaldiFbank.StepSamples);
        int remaining = _pcmCount - consumed;
        if (remaining <= 0)
        {
            _pcmCount = 0;
            return;
        }

        _pcmTail.AsSpan(consumed, remaining).CopyTo(_pcmTail);
        _pcmCount = remaining;
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        Array.Clear(_cacheA);
        if (_cacheB is not null)
            Array.Clear(_cacheB);
        _pcmCount = 0;
    }
}
