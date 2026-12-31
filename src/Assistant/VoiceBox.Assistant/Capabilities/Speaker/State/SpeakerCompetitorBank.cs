using System.Buffers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.State;

/// <summary>
/// 活跃 TTS 竞争原型滚动库：同时学习干播放参考音频与 DTD 确认的纯回声区间，按分区容量管理并发布无锁只读快照。
/// 通过窄调度契约 <see cref="ICompetitorExtractionScheduler"/> 投递后台提取作业，彻底消除与流式通道的循环依赖。
/// </summary>
internal sealed class SpeakerCompetitorBank
{
    private const float DuplicateCosineThreshold = 0.985f;
    private const float MaxPureEchoNearEndProbability = 0.25f;

    private readonly Lock _bankLock = new();
    private readonly int _maxPrototypes;
    private readonly int _maxRenderPrototypes;
    private readonly int _maxEchoPrototypes;
    private readonly List<float[]> _renderPrototypes = [];
    private readonly List<float[]> _echoPrototypes = [];
    private long _generation;
    private BankSnapshot _snapshot = BankSnapshot.Empty;

    private readonly Lock _trackerLock = new();
    private readonly float[] _renderBuffer;
    private readonly int _warmupIntervalSamples;
    private readonly int _refreshIntervalSamples;
    private readonly int _echoWindowSamples;
    private readonly int _echoMaxGapSamples;
    private readonly float _renderActiveRms;
    private readonly bool _trackingEnabled;
    private int _writePos;
    private int _filled;
    private int _samplesSinceSchedule;
    private int _scheduledCount;
    private long _lastRenderEpoch;
    private long _echoEpoch;
    private long _echoRunStart = long.MinValue;
    private long _echoRunEnd = long.MinValue;
    private long _lastEchoScheduledEnd = long.MinValue;
    private int _echoScheduledCount;

    public SpeakerCompetitorBank(int maxPrototypes, int sampleRate = 16000, int windowSamples = 8000, float renderActiveRms = 0.01f)
    {
        if (maxPrototypes < 0)
            throw new ArgumentOutOfRangeException(nameof(maxPrototypes));
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));

        _maxPrototypes = maxPrototypes;
        _maxEchoPrototypes = maxPrototypes >= 2 ? Math.Max(1, maxPrototypes / 2) : maxPrototypes;
        _maxRenderPrototypes = maxPrototypes >= 2 ? maxPrototypes - _maxEchoPrototypes : maxPrototypes;

        int length = Math.Clamp(windowSamples, Math.Max(160, sampleRate / 2), sampleRate);
        _renderBuffer = new float[length];
        _warmupIntervalSamples = length;
        _refreshIntervalSamples = Math.Max(length, sampleRate * 4);
        _echoWindowSamples = length;
        _echoMaxGapSamples = Math.Max(160, sampleRate / 25);
        _renderActiveRms = Math.Max(0f, renderActiveRms);
        _trackingEnabled = maxPrototypes > 0;
    }

    public int MaxPrototypes => _maxPrototypes;

    public BankSnapshot Snapshot => Volatile.Read(ref _snapshot);

    public bool ObservePrototype(ReadOnlySpan<float> embedding, bool isAcousticEcho = false)
    {
        if (_maxPrototypes <= 0 || embedding.IsEmpty || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
            return false;

        var normalized = new float[embedding.Length];
        embedding.CopyTo(normalized);
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(normalized))
            return false;

        lock (_bankLock)
        {
            if ((_renderPrototypes.Count > 0 && _renderPrototypes[0].Length != normalized.Length)
                || (_echoPrototypes.Count > 0 && _echoPrototypes[0].Length != normalized.Length))
            {
                _renderPrototypes.Clear();
                _echoPrototypes.Clear();
            }

            List<float[]> targetList = isAcousticEcho ? _echoPrototypes : _renderPrototypes;
            int targetCap = isAcousticEcho ? _maxEchoPrototypes : _maxRenderPrototypes;
            if (targetCap <= 0)
                return false;

            int duplicateIndex = -1;
            for (int i = 0; i < targetList.Count; i++)
            {
                if (SpeakerEmbeddingMath.CosineSimilarity(targetList[i], normalized) >= DuplicateCosineThreshold)
                {
                    duplicateIndex = i;
                    break;
                }
            }

            if (duplicateIndex >= 0)
            {
                targetList[duplicateIndex] = normalized;
            }
            else
            {
                if (targetList.Count >= targetCap)
                    targetList.RemoveAt(0);
                targetList.Add(normalized);
            }

            var combined = new List<float[]>(_echoPrototypes.Count + _renderPrototypes.Count);
            combined.AddRange(_echoPrototypes);
            combined.AddRange(_renderPrototypes);
            if (combined.Count > _maxPrototypes)
                combined.RemoveRange(_maxPrototypes, combined.Count - _maxPrototypes);

            float[] centroid = SpeakerEmbeddingMath.NormalizedMean(combined);
            if (centroid.Length == 0)
                return false;

            long nextGeneration = checked(++_generation);
            Volatile.Write(ref _snapshot, new BankSnapshot(nextGeneration, centroid, combined.ToArray()));
            return true;
        }
    }

    public void ResetTimeline()
    {
        if (!_trackingEnabled)
            return;

        lock (_trackerLock)
            ResetTimelineLocked();
    }

    public void ObserveRender(
        long streamEpoch,
        ReadOnlySpan<float> renderAudio,
        float renderRms,
        bool playbackActive,
        ICompetitorExtractionScheduler scheduler,
        bool resetTimeline = false)
    {
        if (!_trackingEnabled)
            return;

        if (!playbackActive || renderAudio.IsEmpty || !(renderRms >= _renderActiveRms))
        {
            if (resetTimeline)
            {
                lock (_trackerLock)
                    ResetTimelineLocked();
            }

            return;
        }

        float[]? rented = null;
        int length = 0;
        lock (_trackerLock)
        {
            if (resetTimeline)
            {
                ResetTimelineLocked();
                _lastRenderEpoch = streamEpoch;
            }
            else if (_lastRenderEpoch != streamEpoch)
            {
                _lastRenderEpoch = streamEpoch;
                _writePos = 0;
                _filled = 0;
                _samplesSinceSchedule = 0;
                _scheduledCount = 0;
            }

            AppendRenderLocked(renderAudio);
            _samplesSinceSchedule = checked(_samplesSinceSchedule + renderAudio.Length);
            int interval = _scheduledCount < 2 ? _warmupIntervalSamples : _refreshIntervalSamples;
            if (_filled < _renderBuffer.Length || _samplesSinceSchedule < interval)
                return;

            _samplesSinceSchedule = 0;
            length = _renderBuffer.Length;
            rented = RentLinearCopyLocked();
            _scheduledCount++;
        }

        if (rented is not null)
            scheduler.ScheduleRenderCompetitor(streamEpoch, rented, length);
    }

    private void ResetTimelineLocked()
    {
        _lastRenderEpoch = 0;
        _writePos = 0;
        _filled = 0;
        _samplesSinceSchedule = 0;
        _scheduledCount = 0;
        _echoEpoch = 0;
        _echoRunStart = long.MinValue;
        _echoRunEnd = long.MinValue;
        _lastEchoScheduledEnd = long.MinValue;
        _echoScheduledCount = 0;
    }

    public void ObserveEchoQuality(in ResolvedNearEndQuality quality, bool playbackActive, ICompetitorExtractionScheduler scheduler)
    {
        if (!_trackingEnabled || !playbackActive || quality.StreamEpoch <= 0 || quality.EndSampleExclusive <= quality.StartSample)
            return;

        bool isPureEcho = quality.IsEchoLike
            && !quality.IsNearEndSpeech
            && quality.NearEndProbability >= 0f
            && quality.NearEndProbability < MaxPureEchoNearEndProbability;

        long scheduleStart = 0;
        long scheduleEnd = 0;
        bool shouldSchedule = false;
        lock (_trackerLock)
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

            if (_echoRunEnd - _echoRunStart < _echoWindowSamples)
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
            scheduler.ScheduleEchoCompetitor(quality.StreamEpoch, scheduleStart, scheduleEnd);
    }

    public void Reset()
    {
        lock (_bankLock)
        {
            _renderPrototypes.Clear();
            _echoPrototypes.Clear();
            _generation = checked(_generation + 1);
            Volatile.Write(ref _snapshot, new BankSnapshot(_generation, [], []));
        }

        lock (_trackerLock)
            ResetTimelineLocked();
    }

    private void AppendRenderLocked(ReadOnlySpan<float> samples)
    {
        int capacity = _renderBuffer.Length;
        if (samples.Length >= capacity)
        {
            samples.Slice(samples.Length - capacity).CopyTo(_renderBuffer);
            _writePos = 0;
            _filled = capacity;
            return;
        }

        int first = Math.Min(samples.Length, capacity - _writePos);
        samples.Slice(0, first).CopyTo(_renderBuffer.AsSpan(_writePos, first));
        if (first < samples.Length)
            samples.Slice(first).CopyTo(_renderBuffer.AsSpan(0, samples.Length - first));
        _writePos = (_writePos + samples.Length) % capacity;
        _filled = Math.Min(capacity, _filled + samples.Length);
    }

    private float[] RentLinearCopyLocked()
    {
        float[] output = ArrayPool<float>.Shared.Rent(_renderBuffer.Length);
        int first = _renderBuffer.Length - _writePos;
        Array.Copy(_renderBuffer, _writePos, output, 0, first);
        if (_writePos > 0)
            Array.Copy(_renderBuffer, 0, output, first, _writePos);
        return output;
    }

    internal sealed record BankSnapshot(long Generation, float[] Centroid, IReadOnlyList<float[]> Prototypes)
    {
        public static BankSnapshot Empty { get; } = new(0, [], []);

        public bool IsUsable => Centroid.Length > 0 && Prototypes.Count > 0;
    }
}