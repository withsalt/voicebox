using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingPlaybackObserver(PlaybackStartupGuard? startupGuard = null) : IPlaybackObserver
{
    private readonly Lock _sync = new();
    private readonly List<string> _events = [];
    private readonly List<long> _committedTurns = [];
    private readonly List<long> _abortedTurns = [];
    private readonly List<(long TurnId, string Sentence)> _sentences = [];
    private readonly List<string?> _voiceChanges = [];

    public int StoppedCount { get; private set; }

    public bool ThrowOnFirstWriteCommitted { get; set; }

    public bool GuardActiveDuringBeforeWrite { get; private set; }

    public int GuardRemainingMsDuringBeforeWrite { get; private set; }

    public IReadOnlyList<string> Events
    {
        get { lock (_sync) return [.. _events]; }
    }

    public IReadOnlyList<long> CommittedTurns
    {
        get { lock (_sync) return [.. _committedTurns]; }
    }

    public IReadOnlyList<long> AbortedTurns
    {
        get { lock (_sync) return [.. _abortedTurns]; }
    }

    public IReadOnlyList<(long TurnId, string Sentence)> Sentences
    {
        get { lock (_sync) return [.. _sentences]; }
    }

    public IReadOnlyList<string?> VoiceChanges
    {
        get { lock (_sync) return [.. _voiceChanges]; }
    }

    public void OnBeforeFirstHardwareWrite(long ownerTurnId, int startupGuardMs)
    {
        lock (_sync)
        {
            if (startupGuard is not null)
            {
                if (startupGuardMs > 0)
                    startupGuard.Start(startupGuardMs);
                GuardActiveDuringBeforeWrite = startupGuard.IsActive;
                GuardRemainingMsDuringBeforeWrite = startupGuard.RemainingMilliseconds;
            }

            _events.Add($"Before:{ownerTurnId}:{startupGuardMs}");
        }
    }

    public void OnFirstHardwareWriteCommitted(long ownerTurnId)
    {
        lock (_sync)
        {
            _committedTurns.Add(ownerTurnId);
            _events.Add($"Committed:{ownerTurnId}");
        }

        if (ThrowOnFirstWriteCommitted)
            throw new InvalidOperationException("simulated observer commit failure");
    }

    public void OnFirstHardwareWriteAborted(long ownerTurnId)
    {
        lock (_sync)
        {
            startupGuard?.Clear();
            _abortedTurns.Add(ownerTurnId);
            _events.Add($"Aborted:{ownerTurnId}");
        }
    }

    public void OnSentenceScheduled(long ownerTurnId, string sentence)
    {
        lock (_sync)
        {
            _sentences.Add((ownerTurnId, sentence));
            _events.Add($"Sentence:{ownerTurnId}:{sentence}");
        }
    }

    public void OnPlaybackStopped()
    {
        lock (_sync)
        {
            StoppedCount++;
            _events.Add("Stopped");
        }
    }

    public void OnTtsVoiceChanged(string? voice)
    {
        lock (_sync)
        {
            _voiceChanges.Add(voice);
            _events.Add($"Voice:{voice ?? "<null>"}");
        }
    }
}
