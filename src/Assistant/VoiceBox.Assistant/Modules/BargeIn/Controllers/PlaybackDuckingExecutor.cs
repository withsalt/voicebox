using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Playback.Controllers;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Level-2 lock-owning playback ducking executor. Applies <see cref="PlaybackDuckingPolicy.Command"/>
/// values strictly in per-owner monotonic issuance order under <see cref="_playbackGate"/> so a
/// stale restore can never overwrite a newer duck for the same owner, while independent owners
/// never suppress each other. Always invoked strictly outside <c>NearEndCoordinator._stateLock</c>.
/// </summary>
internal sealed class PlaybackDuckingExecutor
{
    private const int MaxTrackedPlaybackOwners = 16;

    private readonly SpeechPlaybackCoordinator _playback;
    private readonly object _playbackGate = new();
    private readonly PlaybackOwnerSequence[] _playbackSequences = new PlaybackOwnerSequence[MaxTrackedPlaybackOwners];
    private int _playbackSequenceCount;

    public PlaybackDuckingExecutor(SpeechPlaybackCoordinator playback)
        => _playback = playback ?? throw new ArgumentNullException(nameof(playback));

    public bool IsPlaybackActive => _playback.IsPlaybackActive;

    public bool ExecuteDuck(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind != PlaybackDuckingPolicy.Kind.Duck || command.OwnerTurnId <= 0)
            return true;

        lock (_playbackGate)
        {
            if (!TryAdvancePlaybackSequenceLocked(command.OwnerTurnId, command.Sequence))
                return true;
            return _playback.TryDuckPlayback(command.OwnerTurnId, command.Gain, command.OriginalGain);
        }
    }

    public void ExecuteRestore(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind != PlaybackDuckingPolicy.Kind.Restore || command.OwnerTurnId <= 0)
            return;

        lock (_playbackGate)
        {
            if (TryAdvancePlaybackSequenceLocked(command.OwnerTurnId, command.Sequence))
                _playback.TryRestorePlayback(command.OwnerTurnId);
        }
    }

    private bool TryAdvancePlaybackSequenceLocked(long ownerTurnId, long sequence)
    {
        for (int index = 0; index < _playbackSequenceCount; index++)
        {
            if (_playbackSequences[index].OwnerTurnId != ownerTurnId)
                continue;

            if (sequence <= _playbackSequences[index].Sequence)
                return false;

            _playbackSequences[index] = new PlaybackOwnerSequence(ownerTurnId, sequence);
            return true;
        }

        if (_playbackSequenceCount < _playbackSequences.Length)
        {
            _playbackSequences[_playbackSequenceCount++] = new PlaybackOwnerSequence(ownerTurnId, sequence);
            return true;
        }

        int oldest = 0;
        for (int index = 1; index < _playbackSequences.Length; index++)
        {
            if (_playbackSequences[index].Sequence < _playbackSequences[oldest].Sequence)
                oldest = index;
        }

        _playbackSequences[oldest] = new PlaybackOwnerSequence(ownerTurnId, sequence);
        return true;
    }

    private readonly record struct PlaybackOwnerSequence(long OwnerTurnId, long Sequence);
}
