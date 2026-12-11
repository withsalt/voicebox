using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// 维护 Idle 监听候选与 Thinking 打断候选的音频累积及确认门槛。
/// Speaking 阶段打断由 RenderAware DTD 与 NearEndCoordinator 独立授权，不经此类。
/// </summary>
internal sealed class BargeInDetector
{
    private readonly List<float[]> _pendingAudio = [];
    private readonly int _sampleRate;
    private readonly int _channels;
    private long _minSamples;
    private float _minRms;
    private long _samples;
    private double _energy;
    private bool _confirmationMet;

    public BargeInDetector(int minDurationMs, float minRms, int sampleRate, int channels)
    {
        _sampleRate = sampleRate;
        _channels = channels;
        ApplySettings(new BargeInConfirmationSettings(minDurationMs, minRms));
    }

    public bool IsCandidateActive { get; private set; }

    public bool IsConfirmationMet => _confirmationMet;

    public long CandidateSamples => _samples;

    public long InterruptedTurnId { get; private set; }

    public IReadOnlyList<float[]> PendingAudio => _pendingAudio;

    public BargeInConfirmationSettings CurrentSettings { get; private set; }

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

        _pendingAudio.Add(audio.ToArray());
        for (int i = 0; i < audio.Length; i++)
        {
            float sample = audio[i];
            _energy += (double)sample * sample;
        }

        _samples += audio.Length;
        if (_confirmationMet)
            return true;

        if (_samples >= _minSamples && ComputeRms() >= _minRms)
        {
            _confirmationMet = true;
            return true;
        }

        return false;
    }

    public void MarkConfirmedKeepingPendingAudio()
    {
        IsCandidateActive = false;
        _samples = 0;
        _energy = 0;
        _confirmationMet = false;
        InterruptedTurnId = 0;
    }

    public void Clear()
    {
        _pendingAudio.Clear();
        MarkConfirmedKeepingPendingAudio();
    }

    public void ClearPendingAudio() => _pendingAudio.Clear();

    public double ComputeRms() => _samples <= 0 ? 0 : Math.Sqrt(_energy / _samples);

    private void ApplySettings(BargeInConfirmationSettings settings)
    {
        CurrentSettings = settings;
        _minSamples = _sampleRate > 0 && _channels > 0 ? (long)settings.MinDurationMs * _sampleRate * _channels / 1000 : 0;
        _minRms = settings.MinRms;
    }
}
