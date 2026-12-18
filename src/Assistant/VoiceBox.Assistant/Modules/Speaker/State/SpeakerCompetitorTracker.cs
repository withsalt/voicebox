using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Tracks both pure <c>RenderReference</c> playback chunks and DTD-confirmed post-AEC pure-echo
/// timeline intervals, submitting lowest-priority background jobs to keep
/// <see cref="SpeakerCompetitorBank"/> aligned with both dry TTS timbre and real loudspeaker + room
/// + AEC3 residual-echo coloration without any risk of owner-voice contamination.
/// </summary>
internal sealed class SpeakerCompetitorTracker
{
    private const float MaxPureEchoNearEndProbability = 0.25f;

    private readonly object _lock = new();
    private readonly float[] _buffer;
    private readonly int _warmupIntervalSamples;
    private readonly int _refreshIntervalSamples;
    private readonly int _echoWindowSamples;
    private readonly int _echoMaxGapSamples;
    private readonly float _renderActiveRms;
    private readonly bool _enabled;
    private int _writePos;
    private int _filled;
    private int _samplesSinceSchedule;
    private int _scheduledCount;
    private long _lastEpoch;

    // Allocation-free tracker for contiguous post-AEC pure-echo timeline ranges.
    private long _echoEpoch;
    private long _echoRunStart = long.MinValue;
    private long _echoRunEnd = long.MinValue;
    private long _lastEchoScheduledEnd = long.MinValue;
    private int _echoScheduledCount;

    public SpeakerCompetitorTracker(int sampleRate, int captureWindowSamples, float renderActiveRms, int maxPrototypes)
    {
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));
        int length = Math.Clamp(captureWindowSamples, Math.Max(160, sampleRate / 2), sampleRate);
        _buffer = new float[length];
        _warmupIntervalSamples = length;
        _refreshIntervalSamples = Math.Max(length, sampleRate * 4);
        _echoWindowSamples = length;
        _echoMaxGapSamples = Math.Max(160, sampleRate / 25); // tolerate up to 40ms gap between resolved DTD hops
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

    /// <summary>
    /// Zero-allocation audio-thread observer for DTD-resolved post-AEC pure-echo intervals.
    /// Once a clean contiguous echo run spans the target window, dispatches a timeline-range job
    /// so the worker extracts an in-domain residual-echo prototype without touching the audio thread heap.
    /// </summary>
    public void ObserveEchoQuality(in SpeakerNearEndFrameQuality quality, bool playbackActive, SpeakerInferenceScheduler scheduler)
    {
        if (!_enabled || !playbackActive || quality.StreamEpoch <= 0 || quality.EndSampleExclusive <= quality.StartSample)
            return;

        bool isPureEcho = quality.IsEchoLike &&
            !quality.IsNearEndSpeech &&
            quality.NearEndProbability >= 0f &&
            quality.NearEndProbability < MaxPureEchoNearEndProbability;

        long scheduleStart = 0;
        long scheduleEnd = 0;
        bool shouldSchedule = false;
        lock (_lock)
        {
            if (_echoEpoch != quality.StreamEpoch)
            {
                _echoEpoch = quality.StreamEpoch;
                _echoRunStart = long.MinValue;
                _echoRunEnd = long.MinValue;
                _lastEchoScheduledEnd = long.MinValue;
                _echoScheduledCount = 0;
            }

            if (!isPureEcho)
            {
                _echoRunStart = long.MinValue;
                _echoRunEnd = long.MinValue;
                return;
            }

            if (_echoRunStart == long.MinValue || quality.StartSample > _echoRunEnd + _echoMaxGapSamples || quality.StartSample < _echoRunStart)
            {
                _echoRunStart = quality.StartSample;
                _echoRunEnd = quality.EndSampleExclusive;
            }
            else if (quality.EndSampleExclusive > _echoRunEnd)
            {
                _echoRunEnd = quality.EndSampleExclusive;
            }

            long runSpan = _echoRunEnd - _echoRunStart;
            if (runSpan < _echoWindowSamples)
                return;

            long minAdvance = _echoScheduledCount < 2 ? _warmupIntervalSamples : _refreshIntervalSamples;
            if (_lastEchoScheduledEnd != long.MinValue && _echoRunEnd - _lastEchoScheduledEnd < minAdvance)
                return;

            scheduleEnd = _echoRunEnd;
            scheduleStart = scheduleEnd - _echoWindowSamples;
            _lastEchoScheduledEnd = scheduleEnd;
            _echoScheduledCount++;
            _echoRunStart = scheduleEnd;
            shouldSchedule = true;
        }

        if (shouldSchedule)
            scheduler.TryScheduleEchoCompetitor(quality.StreamEpoch, scheduleStart, scheduleEnd);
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
            _echoEpoch = 0;
            _echoRunStart = long.MinValue;
            _echoRunEnd = long.MinValue;
            _lastEchoScheduledEnd = long.MinValue;
            _echoScheduledCount = 0;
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
