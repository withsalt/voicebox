using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Runtime.Control.Contracts;

namespace VoiceBox.Assistant.Runtime.Control.State;

/// <summary>
/// Read-only view of conversation and candidate state shared by the near-end coordinator and audio pipelines.
/// </summary>
internal sealed class ActiveNearEndConversationView
{
    private readonly ITurnStateView _turnState;
    private readonly SpeechCandidateOwner _candidates;

    public ActiveNearEndConversationView(ITurnStateView turnState, SpeechCandidateOwner candidates)
    {
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
    }

    public AssistantState ConversationState => _turnState.ConversationState;

    public long CurrentTurnId => _turnState.TurnId;

    public string? CurrentUserId => _turnState.Snapshot.ActiveUserId;

    public bool IsSpeakingWithoutPendingCandidate => _turnState.ConversationState == AssistantState.Speaking && !_candidates.IsCandidateActive;

    public bool IsIdleWithoutCandidate => _turnState.ConversationState == AssistantState.Idle && !_candidates.IsCandidateActive;
}
