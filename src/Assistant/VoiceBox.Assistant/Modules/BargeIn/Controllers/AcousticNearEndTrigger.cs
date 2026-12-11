using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Acoustic-only trigger strategy (online speaker confirmation disabled): early near-end evidence
/// may temporarily duck playback gain via <see cref="PlaybackDuckingExecutor"/>, and a DTD
/// <see cref="BargeInAction.Interrupt"/> immediately submits a confirmation.
/// </summary>
internal sealed class AcousticNearEndTrigger : INearEndTriggerStrategy
{
    private readonly NearEndCoordinator _coordinator;
    private readonly PlaybackDuckingExecutor _ducking;

    public AcousticNearEndTrigger(NearEndCoordinator coordinator, PlaybackDuckingExecutor ducking)
    {
        _coordinator = coordinator ?? throw new ArgumentNullException(nameof(coordinator));
        _ducking = ducking ?? throw new ArgumentNullException(nameof(ducking));
    }

    public long CommandAuthorizedCount => 0;

    public long CommandDeniedCount => 0;

    public void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        long ownerTurnId = _coordinator.CurrentConversationTurnId;
        PlaybackDuckingPolicy.CommandBatch commands = _coordinator.UpdateDucking(in frame, in decision, ownerTurnId);
        PlaybackDuckingPolicy.Command first = commands.First;
        PlaybackDuckingPolicy.Command second = commands.Second;
        ExecutePlaybackCommand(in first);
        ExecutePlaybackCommand(in second);

        if (decision.Action != BargeInAction.Interrupt)
            return;

        _coordinator.QueueAcousticConfirmation(ownerTurnId, in decision);
    }

    public void OnTriggerSuspended() => RestoreDucking();

    public void OnConversationLeftSpeaking() => RestoreDucking();

    public void OnPlaybackInactive() => RestoreDucking();

    private void RestoreDucking()
    {
        PlaybackDuckingPolicy.Command restore = _coordinator.RestoreDucking();
        if (restore.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_coordinator.IsStateLockHeld);
        _ducking.ExecuteRestore(in restore);
    }

    private void ExecutePlaybackCommand(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_coordinator.IsStateLockHeld);
        switch (command.Kind)
        {
            case PlaybackDuckingPolicy.Kind.Duck:
                if (!_ducking.ExecuteDuck(in command))
                    _coordinator.RollbackDuck(command.Sequence);
                return;
            case PlaybackDuckingPolicy.Kind.Restore:
                _ducking.ExecuteRestore(in command);
                return;
        }
    }
}
