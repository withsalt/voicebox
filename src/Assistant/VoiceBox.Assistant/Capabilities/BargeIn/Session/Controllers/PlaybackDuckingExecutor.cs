using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;

/// <summary>
/// Level-2 独立门锁播放降音执行器：按单归属回合单调序列号顺序向 <see cref="IPlaybackDucker"/> 下发降音/恢复指令，
/// 保证过期恢复永不覆盖较新降音且不同回合互不干扰；始终严格在近端状态锁外调用。
/// </summary>
internal sealed class PlaybackDuckingExecutor(IPlaybackDucker ducker)
{
    private const int MaxTrackedPlaybackOwners = 16;

    private readonly IPlaybackDucker _ducker = ducker ?? throw new ArgumentNullException(nameof(ducker));
    private readonly Lock _playbackGate = new();
    private readonly PlaybackOwnerSequence[] _playbackSequences = new PlaybackOwnerSequence[MaxTrackedPlaybackOwners];
    private int _playbackSequenceCount;

    public bool IsPlaybackActive => _ducker.Activity.IsActive;

    public bool ExecuteDuck(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind != PlaybackDuckingPolicy.Kind.Duck || command.OwnerTurnId <= 0)
            return true;

        lock (_playbackGate)
        {
            if (!TryAdvancePlaybackSequenceLocked(command.OwnerTurnId, command.Sequence, out int slot))
                return true;

            if (_ducker.TryDuck(command.OwnerTurnId, command.Gain, out float previousGain))
            {
                _playbackSequences[slot] = _playbackSequences[slot] with { SavedGain = previousGain };
                return true;
            }

            return false;
        }
    }

    public void ExecuteRestore(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind != PlaybackDuckingPolicy.Kind.Restore || command.OwnerTurnId <= 0)
            return;

        lock (_playbackGate)
        {
            if (TryAdvancePlaybackSequenceLocked(command.OwnerTurnId, command.Sequence, out int slot))
                _ = _ducker.Restore(command.OwnerTurnId, _playbackSequences[slot].SavedGain);
        }
    }

    private bool TryAdvancePlaybackSequenceLocked(long ownerTurnId, long sequence, out int slot)
    {
        for (int index = 0; index < _playbackSequenceCount; index++)
        {
            if (_playbackSequences[index].OwnerTurnId != ownerTurnId)
                continue;

            if (sequence <= _playbackSequences[index].Sequence)
            {
                slot = index;
                return false;
            }

            _playbackSequences[index] = _playbackSequences[index] with { Sequence = sequence };
            slot = index;
            return true;
        }

        if (_playbackSequenceCount < _playbackSequences.Length)
        {
            slot = _playbackSequenceCount++;
            _playbackSequences[slot] = new PlaybackOwnerSequence(ownerTurnId, sequence, SavedGain: 1.0f);
            return true;
        }

        int oldest = 0;
        for (int index = 1; index < _playbackSequences.Length; index++)
        {
            if (_playbackSequences[index].Sequence < _playbackSequences[oldest].Sequence)
                oldest = index;
        }

        slot = oldest;
        _playbackSequences[slot] = new PlaybackOwnerSequence(ownerTurnId, sequence, SavedGain: 1.0f);
        return true;
    }

    private readonly record struct PlaybackOwnerSequence(long OwnerTurnId, long Sequence, float SavedGain);
}