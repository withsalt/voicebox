using VoiceBox.Assistant.Modules.Playback.Controllers;

namespace VoiceBox.Assistant.Modules.Playback.Buffering;

/// <summary>
/// 播放预缓冲门 (抖动缓冲)。开播前先攒够阈值样本再一次性灌入播放队列，之后直通逐块入队。
/// 每个回合新建一个实例，不跨回合复用。
/// </summary>
internal sealed class PrerollGate
{
    private readonly int _thresholdSamples;
    private readonly BoundedPlaybackWriter _playbackWriter;
    private readonly List<float[]> _buffered = [];
    private long _bufferedSamples;
    private bool _released;

    public PrerollGate(int thresholdSamples, BoundedPlaybackWriter playbackWriter)
    {
        _thresholdSamples = thresholdSamples;
        _playbackWriter = playbackWriter ?? throw new ArgumentNullException(nameof(playbackWriter));
        _released = thresholdSamples <= 0;
    }

    public async Task EnqueueAsync(float[] buffer, int count, CancellationToken ct)
    {
        if (count <= 0)
            return;

        if (_released)
        {
            await _playbackWriter.EnqueueAsync(buffer, count, ct).ConfigureAwait(false);
            return;
        }

        _buffered.Add(buffer.AsSpan(0, count).ToArray());
        _bufferedSamples += count;
        if (_bufferedSamples >= _thresholdSamples)
            await ReleaseAsync(ct).ConfigureAwait(false);
    }

    public async Task FlushAsync(CancellationToken ct)
    {
        if (!_released)
            await ReleaseAsync(ct).ConfigureAwait(false);
    }

    private async Task ReleaseAsync(CancellationToken ct)
    {
        _released = true;
        foreach (float[] block in _buffered)
            await _playbackWriter.EnqueueAsync(block, block.Length, ct).ConfigureAwait(false);
        _buffered.Clear();
        _bufferedSamples = 0;
    }
}
