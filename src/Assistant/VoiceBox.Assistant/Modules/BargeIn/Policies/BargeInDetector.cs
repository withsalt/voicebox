using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// 维护 Idle 监听候选与 Thinking 打断候选的音频累积及确认门槛。
/// Speaking 阶段打断由 RenderAware DTD 与 NearEndCoordinator 独立授权，不经此类。
/// </summary>
internal sealed class BargeInDetector
{
    private const int DefaultMaxPendingDurationSeconds = 30;
    private const long FallbackMaxPendingSamples = 16000L * DefaultMaxPendingDurationSeconds;

    private readonly Queue<PendingChunk> _pendingAudio = new();
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly long _baseMaxPendingSamples;
    private long _maxPendingSamples;
    private long _minSamples;
    private float _minRms;
    private long _samples;
    private double _energy;
    private int _headOffset;
    private bool _confirmationMet;

    public BargeInDetector(int minDurationMs, float minRms, int sampleRate, int channels, long maxPendingSamples = 0)
    {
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

    public long CandidateSamples => _samples;

    public long InterruptedTurnId { get; private set; }

    public void BeginCandidate(long interruptedTurnId, BargeInConfirmationSettings settings)
    {
        Clear();
        ApplySettings(settings);
        IsCandidateActive = true;
        InterruptedTurnId = interruptedTurnId;
    }

    public bool AddAudio(ReadOnlySpan<float> audio)
    {
        if (!IsCandidateActive || audio.IsEmpty)
            return false;

        if (audio.Length >= _maxPendingSamples)
        {
            _pendingAudio.Clear();
            _samples = 0;
            _energy = 0;
            _headOffset = 0;
            int keep = (int)_maxPendingSamples;
            audio = audio.Slice(audio.Length - keep, keep);
        }

        double chunkEnergy = ComputeEnergy(audio);
        _pendingAudio.Enqueue(new PendingChunk(audio.ToArray(), chunkEnergy));
        _energy += chunkEnergy;
        _samples += audio.Length;
        TrimToMaxPendingSamples();

        if (_confirmationMet)
            return true;

        if (_samples >= _minSamples && ComputeRms() >= _minRms)
        {
            _confirmationMet = true;
            return true;
        }

        return false;
    }

    public List<float[]> TakePendingAudioAndClear()
    {
        if (_pendingAudio.Count == 0)
        {
            Clear();
            return [];
        }

        var chunks = new List<float[]>(_pendingAudio.Count);
        bool first = true;
        while (_pendingAudio.TryDequeue(out PendingChunk chunk))
        {
            if (first && _headOffset > 0)
            {
                chunks.Add(chunk.Samples.AsSpan(_headOffset).ToArray());
            }
            else
            {
                chunks.Add(chunk.Samples);
            }
            first = false;
        }

        Clear();
        return chunks;
    }

    public void Clear()
    {
        _pendingAudio.Clear();
        IsCandidateActive = false;
        _samples = 0;
        _energy = 0;
        _headOffset = 0;
        _confirmationMet = false;
        InterruptedTurnId = 0;
    }

    public double ComputeRms() => _samples <= 0 ? 0 : Math.Sqrt(Math.Max(0, _energy) / _samples);

    private void ApplySettings(BargeInConfirmationSettings settings)
    {
        _minSamples = _sampleRate > 0 && _channels > 0 ? (long)settings.MinDurationMs * _sampleRate * _channels / 1000 : 0;
        _maxPendingSamples = Math.Max(_baseMaxPendingSamples, _minSamples);
        _minRms = settings.MinRms;
    }

    private void TrimToMaxPendingSamples()
    {
        long excess = _samples - _maxPendingSamples;
        while (excess > 0 && _pendingAudio.Count > 0)
        {
            PendingChunk head = _pendingAudio.Peek();
            int available = head.Samples.Length - _headOffset;
            if (available <= excess)
            {
                _ = _pendingAudio.Dequeue();
                double removedEnergy = _headOffset == 0 ? head.Energy : ComputeEnergy(head.Samples.AsSpan(_headOffset, available));
                _energy = Math.Max(0, _energy - removedEnergy);
                _samples -= available;
                excess -= available;
                _headOffset = 0;
            }
            else
            {
                int trim = (int)excess;
                double removedEnergy = ComputeEnergy(head.Samples.AsSpan(_headOffset, trim));
                _energy = Math.Max(0, _energy - removedEnergy);
                _samples -= trim;
                _headOffset += trim;
                excess = 0;
            }
        }

        if (_samples <= 0)
            _energy = 0;
    }

    private static double ComputeEnergy(ReadOnlySpan<float> audio)
    {
        double energy = 0;
        for (int i = 0; i < audio.Length; i++)
        {
            float sample = audio[i];
            energy += (double)sample * sample;
        }
        return energy;
    }

    private readonly record struct PendingChunk(float[] Samples, double Energy);
}
