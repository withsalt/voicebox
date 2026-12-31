using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>共享于近端打断会话与音频管线的只读状态视图（直接读取权威 <see cref="StateStore"/> 与候选门控）。</summary>
internal sealed class ActiveNearEndConversationView : INearEndConversationState
{
    private readonly StateStore _stateStore;
    private readonly SpeechCandidateGate _candidates;

    public ActiveNearEndConversationView(StateStore stateStore, SpeechCandidateGate candidates)
    {
        _stateStore = stateStore ?? throw new ArgumentNullException(nameof(stateStore));
        _candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
    }

    public AssistantState ConversationState => _stateStore.Current.ConversationState;

    public long CurrentTurnId => _stateStore.Current.ActiveTurn.TurnId;

    public string? CurrentUserId => _stateStore.Current.ActiveTurn.ActiveUserId;

    public bool IsSpeakingWithoutPendingCandidate => _stateStore.Current.ConversationState == AssistantState.Speaking && !_candidates.IsCandidateActive;

    public bool IsIdleWithoutCandidate => _stateStore.Current.ConversationState == AssistantState.Idle && !_candidates.IsCandidateActive;
}
