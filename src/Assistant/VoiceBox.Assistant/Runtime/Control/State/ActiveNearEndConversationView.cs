using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Runtime.Control.Contracts;

namespace VoiceBox.Assistant.Runtime.Control.State;

/// <summary>
/// Read-only view of conversation, candidate and validation state shared by the near-end data
/// plane and capture/render pipelines without depending on control-plane handlers.
/// </summary>
internal sealed class ActiveNearEndConversationView : IActiveNearEndConversationView
{
    private readonly ITurnStateView _turnState;
    private readonly SpeechCandidateOwner _candidates;
    private readonly BargeInValidationTurnOwner _validation;

    public ActiveNearEndConversationView(ITurnStateView turnState, SpeechCandidateOwner candidates, BargeInValidationTurnOwner validation)
    {
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
        _validation = validation ?? throw new ArgumentNullException(nameof(validation));
    }

    public AssistantState ConversationState => _turnState.ConversationState;

    public long CurrentTurnId => _turnState.TurnId;

    /// <summary>
    /// 播放中且没有正在累积/验证的语音候选 —— 主动近端 barge-in 触发的前置条件。
    /// </summary>
    public bool IsSpeakingWithoutPendingCandidate
        => _turnState.ConversationState == AssistantState.Speaking && !_candidates.IsCandidateActive && !_validation.HasValidation;

    /// <summary>
    /// 是否处于"真正空闲": Idle 且没有正在累积的语音候选。连续对话窗口的超时判定只应在
    /// 该状态下进行, 否则会把候选累积期/回合进行中的用户语音掐断在半截。
    /// </summary>
    public bool IsIdleWithoutCandidate
        => _turnState.ConversationState == AssistantState.Idle && !_candidates.IsCandidateActive && !_validation.HasValidation;
}
