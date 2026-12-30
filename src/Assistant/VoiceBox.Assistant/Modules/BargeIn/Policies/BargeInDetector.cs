using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// 维护 Idle 监听候选与 Thinking 打断候选的 <see cref="AudioSegment"/> 区间累积及能量确认门槛。
/// 音频本身保留在共享 <see cref="AudioTrack"/>，本类零音频拷贝并使用 O(1) 摊还头部裁剪 + double SIMD 能量计算。
/// Speaking 阶段打断由 RenderAware DTD 与 NearEndCoordinator 独立授权，不经此类。
/// </summary>
internal sealed class BargeInDetector
{
    private const int DefaultMaxPendingDurationSeconds = 30;
    private const long FallbackMaxPendingSamples = 16000L * DefaultMaxPendingDurationSeconds;
    private const int PeriodicDriftRefreshInterval = 256;

    private readonly AudioTrack _processedTrack;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly long _baseMaxPendingSamples;
    private long _maxPendingSamples;
    private long _minSamples;
    private float _minRms;
    private AudioSegment _candidateSegment;
    private long _candidateTrackGeneration;
    private double _energy;
    private int _incrementalTrimCount;
    private bool _confirmationMet;

    public BargeInDetector(AudioTrack processedTrack, int minDurationMs, float minRms, int sampleRate, int channels, long maxPendingSamples = 0)
    {
        _processedTrack = processedTrack ?? throw new ArgumentNullException(nameof(processedTrack));
        _sampleRate = sampleRate;
        _channels = channels;
        _baseMaxPendingSamples = maxPendingSamples > 0
            ? maxPendingSamples
            : _sampleRate > 0 && _channels > 0
                ? (long)_sampleRate * _channels * DefaultMaxPendingDurationSeconds
                : FallbackMaxPendingSamples;
        ApplySettings(new BargeInConfirmationSettings(minDurationMs, minRms));
    }

    public bool IsCandidateActive { get; private set; }

    public bool IsConfirmationMet => _confirmationMet;

    public long CandidateSamples => _candidateSegment.Length;

    public long InterruptedTurnId { get; private set; }

    public void BeginCandidate(long interruptedTurnId, BargeInConfirmationSettings settings)
    {
        Clear();
        ApplySettings(settings);
        IsCandidateActive = true;
        InterruptedTurnId = interruptedTurnId;
    }

    public bool AddSegment(in AudioSegment segment)
    {
        if (!IsCandidateActive || !segment.IsNonEmpty)
            return false;

        // Cleanly reset candidate accumulation on stream epoch change or non-contiguous gap (either direction)
        // rather than throwing or bridging holes.
        if (_candidateSegment.IsNonEmpty &&
            (segment.StreamEpoch != _candidateSegment.StreamEpoch ||
             segment.StartSample > _candidateSegment.EndSampleExclusive ||
             segment.EndSampleExclusive < _candidateSegment.StartSample))
        {
            ResetAccumulation();
        }

        if (segment.Length >= _maxPendingSamples)
        {
            var tail = new AudioSegment(segment.StreamEpoch, segment.EndSampleExclusive - _maxPendingSamples, segment.EndSampleExclusive);
            RecomputeClampedSegmentEnergy(in tail, resetConfirmationOnChange: true);
        }
        else if (!_candidateSegment.IsNonEmpty)
        {
            AudioTrackBounds bounds = _processedTrack.GetBounds();
            if (bounds.HasData &&
                bounds.StreamEpoch == segment.StreamEpoch &&
                _processedTrack.TryComputeEnergy(in segment, bounds.TimelineGeneration, out double chunkEnergy, out AudioReadStatus status) &&
                status == AudioReadStatus.Ok)
            {
                _candidateSegment = segment;
                _candidateTrackGeneration = bounds.TimelineGeneration;
                _energy = chunkEnergy;
                _incrementalTrimCount = 0;
            }
            else
            {
                RecomputeClampedSegmentEnergy(in segment, resetConfirmationOnChange: true);
            }
        }
        else if (segment.StartSample < _candidateSegment.StartSample)
        {
            // Rare out-of-order prefix overlap (guaranteed contiguous/overlapping by gap check above).
            var merged = new AudioSegment(segment.StreamEpoch, segment.StartSample, Math.Max(_candidateSegment.EndSampleExclusive, segment.EndSampleExclusive));
            if (merged.Length > _maxPendingSamples)
                merged = new AudioSegment(merged.StreamEpoch, merged.EndSampleExclusive - _maxPendingSamples, merged.EndSampleExclusive);
            RecomputeClampedSegmentEnergy(in merged, resetConfirmationOnChange: true);
        }
        else if (segment.EndSampleExclusive > _candidateSegment.EndSampleExclusive)
        {
            long extensionStart = Math.Max(segment.StartSample, _candidateSegment.EndSampleExclusive);
            var extension = new AudioSegment(segment.StreamEpoch, extensionStart, segment.EndSampleExclusive);
            if (_processedTrack.TryComputeEnergy(in extension, _candidateTrackGeneration, out double addedEnergy, out AudioReadStatus status) &&
                status == AudioReadStatus.Ok)
            {
                _candidateSegment = new AudioSegment(segment.StreamEpoch, _candidateSegment.StartSample, segment.EndSampleExclusive);
                _energy += addedEnergy;
                TrimHeadToMaxPendingSamples();
            }
            else if (status is AudioReadStatus.Discontinuity or AudioReadStatus.EpochChanged)
            {
                // Timeline generation shifted: never splice old-generation prefix with the new generation.
                ResetAccumulation();
                RecomputeClampedSegmentEnergy(in segment, resetConfirmationOnChange: true);
            }
            else
            {
                var merged = new AudioSegment(segment.StreamEpoch, _candidateSegment.StartSample, segment.EndSampleExclusive);
                if (merged.Length > _maxPendingSamples)
                    merged = new AudioSegment(merged.StreamEpoch, merged.EndSampleExclusive - _maxPendingSamples, merged.EndSampleExclusive);
                RecomputeClampedSegmentEnergy(in merged, resetConfirmationOnChange: true);
            }
        }

        if (_confirmationMet)
            return true;

        if (_candidateSegment.Length >= _minSamples && ComputeRms() >= _minRms)
        {
            _confirmationMet = true;
            return true;
        }

        return false;
    }

    public AudioSegment TakePendingSegmentAndClear()
    {
        AudioSegment pending = _candidateSegment;
        long trackGeneration = _candidateTrackGeneration;
        Clear();

        if (!pending.IsNonEmpty)
            return AudioSegment.Empty;

        AudioTrackBounds bounds = _processedTrack.GetBounds();
        if (!bounds.HasData ||
            bounds.StreamEpoch != pending.StreamEpoch ||
            (trackGeneration != 0 && bounds.TimelineGeneration != trackGeneration) ||
            pending.EndSampleExclusive > bounds.EndSampleExclusive)
        {
            return AudioSegment.Empty;
        }

        return pending.StartSample < bounds.RetainedStartSample
            ? pending.ClampStart(bounds.RetainedStartSample)
            : pending;
    }

    public void Clear()
    {
        ResetAccumulation();
        IsCandidateActive = false;
        InterruptedTurnId = 0;
    }

    public double ComputeRms() => _candidateSegment.Length <= 0 ? 0 : Math.Sqrt(Math.Max(0, _energy) / _candidateSegment.Length);

    private void ResetAccumulation()
    {
        _candidateSegment = AudioSegment.Empty;
        _candidateTrackGeneration = 0;
        _energy = 0;
        _incrementalTrimCount = 0;
        _confirmationMet = false;
    }

    private void ApplySettings(BargeInConfirmationSettings settings)
    {
        _minSamples = _sampleRate > 0 && _channels > 0 ? (long)settings.MinDurationMs * _sampleRate * _channels / 1000 : 0;
        _maxPendingSamples = Math.Max(_baseMaxPendingSamples, _minSamples);
        _minRms = settings.MinRms;
    }

    private void TrimHeadToMaxPendingSamples()
    {
        if (_candidateSegment.Length <= _maxPendingSamples)
            return;

        long oldStart = _candidateSegment.StartSample;
        long newStart = _candidateSegment.EndSampleExclusive - _maxPendingSamples;
        var trimmedHead = new AudioSegment(_candidateSegment.StreamEpoch, oldStart, newStart);
        _candidateSegment = new AudioSegment(_candidateSegment.StreamEpoch, newStart, _candidateSegment.EndSampleExclusive);

        // Amortized O(1) sliding energy subtraction with periodic exact refresh to prevent unbounded ulp drift.
        if (++_incrementalTrimCount < PeriodicDriftRefreshInterval &&
            _processedTrack.TryComputeEnergy(in trimmedHead, _candidateTrackGeneration, out double removedEnergy, out AudioReadStatus status) &&
            status == AudioReadStatus.Ok)
        {
            _energy = Math.Max(0.0, _energy - removedEnergy);
        }
        else
        {
            _incrementalTrimCount = 0;
            RecomputeClampedSegmentEnergy(in _candidateSegment, resetConfirmationOnChange: false);
        }
    }

    private void RecomputeClampedSegmentEnergy(in AudioSegment requested, bool resetConfirmationOnChange)
    {
        AudioTrackBounds bounds = _processedTrack.GetBounds();
        if (!bounds.HasData || bounds.StreamEpoch != requested.StreamEpoch)
        {
            ResetAccumulation();
            return;
        }

        long start = Math.Max(requested.StartSample, bounds.RetainedStartSample);
        long end = Math.Min(requested.EndSampleExclusive, bounds.EndSampleExclusive);
        if (end <= start)
        {
            ResetAccumulation();
            return;
        }

        var clamped = new AudioSegment(requested.StreamEpoch, start, end);
        if (_processedTrack.TryComputeEnergy(in clamped, bounds.TimelineGeneration, out double energy, out AudioReadStatus status) &&
            status == AudioReadStatus.Ok)
        {
            bool lostAudioOrGeneration =
                clamped != requested ||
                (_candidateTrackGeneration != 0 && _candidateTrackGeneration != bounds.TimelineGeneration);
            _candidateSegment = clamped;
            _candidateTrackGeneration = bounds.TimelineGeneration;
            _energy = energy;
            _incrementalTrimCount = 0;
            if (resetConfirmationOnChange || lostAudioOrGeneration)
                _confirmationMet = false;
        }
        else
        {
            ResetAccumulation();
        }
    }
}
