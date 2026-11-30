using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Acoustic-only trigger strategy (online speaker confirmation disabled): early near-end evidence
/// may temporarily duck playback gain, and a DTD <see cref="BargeInAction.Interrupt"/> immediately
/// submits a confirmation without creating speaker candidates or background waits.
/// </summary>
internal sealed class AcousticNearEndTrigger : INearEndTriggerStrategy
{
    private readonly NearEndState _state;
    private readonly NearEndConfirmationCoordinator _confirmation;
    private readonly IActiveNearEndConversationView _conversation;
    private readonly NearEndEffectExecutor _effects;

    public AcousticNearEndTrigger(
        NearEndState state,
        NearEndConfirmationCoordinator confirmation,
        IActiveNearEndConversationView conversation,
        NearEndEffectExecutor effects)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _confirmation = confirmation ?? throw new ArgumentNullException(nameof(confirmation));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _effects = effects ?? throw new ArgumentNullException(nameof(effects));
    }

    public long CommandAuthorizedCount => 0;

    public long CommandDeniedCount => 0;

    public void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        long ownerTurnId = _conversation.CurrentTurnId;
        PlaybackDuckingPolicy.CommandBatch commands = _state.UpdateDucking(in frame, in decision, ownerTurnId);
        PlaybackDuckingPolicy.Command first = commands.First;
        PlaybackDuckingPolicy.Command second = commands.Second;
        ExecutePlaybackCommand(in first);
        ExecutePlaybackCommand(in second);

        if (decision.Action != BargeInAction.Interrupt)
            return;

        _confirmation.QueueAcousticConfirmation(ownerTurnId, in decision);
    }

    public void OnTriggerSuspended() => RestoreDucking();

    public void OnConversationLeftSpeaking() => RestoreDucking();

    public void OnPlaybackInactive() => RestoreDucking();

    private void RestoreDucking()
    {
        PlaybackDuckingPolicy.Command restore = _state.RestoreDucking();
        if (restore.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_state.IsLockHeld);
        _effects.ExecuteRestore(in restore);
    }

    private void ExecutePlaybackCommand(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_state.IsLockHeld);
        switch (command.Kind)
        {
            case PlaybackDuckingPolicy.Kind.Duck:
                NearEndEffectResult result = _effects.Execute(
                    new NearEndEffect.DuckPlayback(command.OwnerTurnId, command.Gain, command.OriginalGain, command.Sequence));
                if (!result.Succeeded)
                    _state.RollbackDuck(command.Sequence);
                return;
            case PlaybackDuckingPolicy.Kind.Restore:
                _effects.ExecuteRestore(in command);
                return;
        }
    }
}
