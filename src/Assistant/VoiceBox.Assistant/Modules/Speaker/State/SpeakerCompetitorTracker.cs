using VoiceBox.Assistant.Modules.Speaker.Evidence;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Allocation-free audio-thread ring over pure <c>RenderReference</c> playback samples. Periodically
/// extracts a clean playback chunk and submits a lowest-priority background job to keep
/// <see cref="SpeakerCompetitorBank"/> aligned with the currently active TTS voice without any risk
/// of owner-voice contamination.
/// </summary>
internal sealed class SpeakerCompetitorTracker
{
    private readonly object _lock = new();
    private readonly float[] _buffer;
    private readonly int _warmupIntervalSamples;
    private readonly int _refreshIntervalSamples;
    private readonly float _renderActiveRms;
    private readonly bool _enabled;
    private int _writePos;
    private int _filled;
    private int _samplesSinceSchedule;
    private int _scheduledCount;
    private long _lastEpoch;

    public SpeakerCompetitorTracker(int sampleRate, int captureWindowSamples, float renderActiveRms, int maxPrototypes)
    {
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));
        int length = Math.Clamp(captureWindowSamples, Math.Max(160, sampleRate / 2), sampleRate);
        _buffer = new float[length];
        _warmupIntervalSamples = length;
        _refreshIntervalSamples = Math.Max(length, sampleRate * 4);
        _renderActiveRms = Math.Max(0f, renderActiveRms);
        _enabled = maxPrototypes > 0;
    }

    public void ObserveRender(long streamEpoch, ReadOnlySpan<float> renderAudio, float renderRms, bool playbackActive, SpeakerInferenceScheduler scheduler)
    {
        if (!_enabled || !playbackActive || renderAudio.IsEmpty || !(renderRms >= _renderActiveRms))
            return;

        float[]? snapshot = null;
        lock (_lock)
        {
            if (_lastEpoch != streamEpoch)
            {
                _lastEpoch = streamEpoch;
                _writePos = 0;
                _filled = 0;
                _samplesSinceSchedule = 0;
                _scheduledCount = 0;
            }

            AppendLocked(renderAudio);
            _samplesSinceSchedule = checked(_samplesSinceSchedule + renderAudio.Length);
            int interval = _scheduledCount < 2 ? _warmupIntervalSamples : _refreshIntervalSamples;
            if (_filled < _buffer.Length || _samplesSinceSchedule < interval)
                return;

            _samplesSinceSchedule = 0;
            snapshot = CopyLinearLocked();
            _scheduledCount++;
        }

        if (snapshot is not null)
            scheduler.TryScheduleCompetitor(streamEpoch, snapshot);
    }

    public void Reset()
    {
        lock (_lock)
        {
            _writePos = 0;
            _filled = 0;
            _samplesSinceSchedule = 0;
            _scheduledCount = 0;
            _lastEpoch = 0;
        }
    }

    private void AppendLocked(ReadOnlySpan<float> samples)
    {
        int capacity = _buffer.Length;
        if (samples.Length >= capacity)
        {
            samples.Slice(samples.Length - capacity).CopyTo(_buffer);
            _writePos = 0;
            _filled = capacity;
            return;
        }

        int first = Math.Min(samples.Length, capacity - _writePos);
        samples.Slice(0, first).CopyTo(_buffer.AsSpan(_writePos, first));
        if (first < samples.Length)
            samples.Slice(first).CopyTo(_buffer.AsSpan(0, samples.Length - first));
        _writePos = (_writePos + samples.Length) % capacity;
        _filled = Math.Min(capacity, _filled + samples.Length);
    }

    private float[] CopyLinearLocked()
    {
        var output = new float[_buffer.Length];
        int first = _buffer.Length - _writePos;
        Array.Copy(_buffer, _writePos, output, 0, first);
        if (_writePos > 0)
            Array.Copy(_buffer, 0, output, first, _writePos);
        return output;
    }
}
