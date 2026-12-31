using System.Buffers;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;

namespace VoiceBox.Assistant.Capabilities.Playback.Buffering;

/// <summary>
/// 播放预缓冲门（抖动缓冲）：开播前先攒够阈值样本再一次性灌入播放队列，释放后走零拷贝直通逐块入队。
/// 每个回合新建一个实例，不跨回合复用。
/// </summary>
internal sealed class PrerollGate : IDisposable
{
    private readonly int _thresholdSamples;
    private readonly BoundedPlaybackWriter _playbackWriter;
    private readonly List<(float[] Buffer, int Count)> _buffered = [];
    private long _bufferedSamples;
    private bool _released;

    public PrerollGate(int thresholdSamples, BoundedPlaybackWriter playbackWriter)
    {
        _thresholdSamples = thresholdSamples;
        _playbackWriter = playbackWriter ?? throw new ArgumentNullException(nameof(playbackWriter));
        _released = thresholdSamples <= 0;
    }

    public ValueTask EnqueueAsync(ReadOnlyMemory<float> samples, CancellationToken ct)
    {
        if (samples.IsEmpty)
            return ValueTask.CompletedTask;

        if (_released)
            return _playbackWriter.EnqueueAsync(samples, ct);

        float[] rented = ArrayPool<float>.Shared.Rent(samples.Length);
        samples.Span.CopyTo(rented);
        _buffered.Add((rented, samples.Length));
        _bufferedSamples += samples.Length;
        return _bufferedSamples >= _thresholdSamples ? ReleaseAsync(ct) : ValueTask.CompletedTask;
    }

    public ValueTask EnqueueAsync(float[] buffer, int count, CancellationToken ct)
        => count <= 0 ? ValueTask.CompletedTask : EnqueueAsync(buffer.AsMemory(0, count), ct);

    public ValueTask FlushAsync(CancellationToken ct) => _released ? ValueTask.CompletedTask : ReleaseAsync(ct);

    public void Dispose() => ReturnBufferedArrays();

    private async ValueTask ReleaseAsync(CancellationToken ct)
    {
        _released = true;
        try
        {
            for (int i = 0; i < _buffered.Count; i++)
            {
                (float[] block, int count) = _buffered[i];
                try
                {
                    await _playbackWriter.EnqueueAsync(block.AsMemory(0, count), ct).ConfigureAwait(false);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(block);
                    _buffered[i] = default;
                }
            }
        }
        finally
        {
            ReturnBufferedArrays();
        }
    }

    private void ReturnBufferedArrays()
    {
        for (int i = 0; i < _buffered.Count; i++)
        {
            if (_buffered[i].Buffer is { } block)
                ArrayPool<float>.Shared.Return(block);
        }

        _buffered.Clear();
        _bufferedSamples = 0;
    }
}
