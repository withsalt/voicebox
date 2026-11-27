using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Extensions;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;

namespace VoiceBox.Assistant.Runtime.Control.Handlers;

/// <summary>
/// Single control-plane owner for single-talk speaker authorization: opening the candidate on
/// speech start, skipping redundant verification for wakeup-authorized replays, resolving verdicts,
/// parking whole-utterance recognition results while pending, and completing denied turns.
/// </summary>
internal sealed class SingleTalkAuthorizationHandler
{
    private readonly ITurnStateView _turnState;
    private readonly TurnCommitPort _commit;
    private readonly ControlOperationRegistry _operations;
    private readonly VadSpeakerGateCoordinator _speakerGate;
    private readonly BargeInHandler _bargeIn;
    private readonly ILogger _logger;
    private TurnSignal? _parkedCompletion;
    private bool _skipForReplayCandidate;

    public SingleTalkAuthorizationHandler(
        ITurnStateView turnState,
        TurnCommitPort commit,
        ControlOperationRegistry operations,
        VadSpeakerGateCoordinator speakerGate,
        BargeInHandler bargeIn,
        ILogger logger)
    {
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _operations = operations ?? throw new ArgumentNullException(nameof(operations));
        _speakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
        _bargeIn = bargeIn ?? throw new ArgumentNullException(nameof(bargeIn));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public void MarkReplayCandidateSkipped() => _skipForReplayCandidate = true;

    public void ClearReplayCandidateSkip() => _skipForReplayCandidate = false;

    public void ClearParked() => _parkedCompletion = null;

    /// <summary>
    /// With the effective SingleTalk purpose every Idle utterance carries its own owner-speaker
    /// candidate; the Listening turn then opens as <c>PendingSpeaker</c>. Confirmation.Enable
    /// off (no speaker module) keeps the plain <c>NotRequired</c> path.
    /// </summary>
    public TurnAuthorizationStatus EnsureCandidate(bool wakeupReplayAuthorized = false)
    {
        if (!_speakerGate.IsSingleTalkEffective)
            return TurnAuthorizationStatus.NotRequired;
        if (wakeupReplayAuthorized || _skipForReplayCandidate)
        {
            _skipForReplayCandidate = false;
            return TurnAuthorizationStatus.NotRequired;
        }

        if (_speakerGate.ActivePurpose != SpeakerVerificationPurpose.SingleTalk)
            _speakerGate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        return TurnAuthorizationStatus.PendingSpeaker;
    }

    public bool IsSingleTalkTurnPending()
    {
        TurnSnapshot snapshot = _turnState.Snapshot;
        return snapshot.ValidationTurnId == 0 &&
            snapshot.ConversationState is (AssistantState.Listening or AssistantState.Recognizing) &&
            snapshot.Authorization == TurnAuthorizationStatus.PendingSpeaker;
    }

    /// <summary>
    /// Decides how a whole-utterance recognition result meets the current turn's identity gate.
    /// A plain turn (<c>NotRequired</c>/<c>Authorized</c>) proceeds to the Kernel; a pending
    /// single-talk verdict parks the result; a denied verdict drops it and completes the turn
    /// without a response. ASR text never substitutes for the speaker verdict.
    /// </summary>
    public RecognitionCompletionGate ObserveCompletionGate(long turnId)
    {
        TurnSnapshot snapshot = _turnState.Snapshot;
        if (snapshot.TurnId != turnId ||
            snapshot.ValidationTurnId != 0 ||
            snapshot.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
        {
            return RecognitionCompletionGate.Proceed;
        }

        if (snapshot.Authorization == TurnAuthorizationStatus.PendingSpeaker)
            return RecognitionCompletionGate.Park;
        return snapshot.Authorization.IsDenied() ? RecognitionCompletionGate.Drop : RecognitionCompletionGate.Proceed;
    }

    public void HandleGatedCompletion(AssistantSignal signal, RecognitionCompletionGate gate)
    {
        if (gate == RecognitionCompletionGate.Park)
        {
            ParkCompletion(TurnSignal.RecognitionCompleted(signal.TurnId, signal.OperationId, signal.Text ?? string.Empty, TimeSpan.FromTicks(signal.DurationTicks)));
            return;
        }

        if (gate == RecognitionCompletionGate.Drop)
            CompleteTurnWithoutResponse(signal.TurnId);
    }

    /// <summary>
    /// Prepares a pending single-talk verdict without committing yet (preserving audio feed
    /// ordering on the speaking path) or commits immediately when invoked from the speaker gate.
    /// </summary>
    public bool TryPrepareVerdict(BargeInSpeakerGateStatus status, long operationId, bool resetGate, out TurnSignal signal)
    {
        signal = default;
        if (status == BargeInSpeakerGateStatus.Pending)
            return false;

        TurnSnapshot snapshot = _turnState.Snapshot;
        if (snapshot.ValidationTurnId != 0 ||
            snapshot.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing) ||
            snapshot.Authorization != TurnAuthorizationStatus.PendingSpeaker)
        {
            return false;
        }

        TurnAuthorizationStatus resolved;
        string reason;
        if (status == BargeInSpeakerGateStatus.Match)
        {
            resolved = TurnAuthorizationStatus.Authorized;
            reason = "speaker-match";
            _logger.LogDebug("单讲身份复核通过: turnId={TurnId}。", snapshot.TurnId);
        }
        else
        {
            SpeakerVerificationStatus denied = _speakerGate.LastDeniedStatus;
            resolved = denied switch
            {
                SpeakerVerificationStatus.Mismatch => TurnAuthorizationStatus.DeniedMismatch,
                SpeakerVerificationStatus.InsufficientEvidence => TurnAuthorizationStatus.DeniedInsufficientEvidence,
                _ => TurnAuthorizationStatus.DeniedUnavailable,
            };
            reason = $"command-denied-{denied}";
            _logger.LogInformation("单讲身份复核未通过 ({Status}): turnId={TurnId}, 本句识别结果不会进入语义回合。", denied, snapshot.TurnId);
        }

        if (resetGate)
            _speakerGate.Reset();

        signal = TurnSignal.AuthorizationResolved(snapshot.TurnId, operationId, resolved, candidateId: 0, reason);
        return true;
    }

    public void CommitPreparedVerdict(in TurnSignal signal)
    {
        // The verdict may arrive after the turn already ended (failure, stop); a rejected commit
        // then leaves nothing to apply.
        KernelCommitResult kernel = _commit.TryCommit(signal);
        if (kernel.Accepted)
            ApplyAuthorizationToParkedCompletion(signal.TurnId);
    }

    public void ResolveVerdict(BargeInSpeakerGateStatus status, long operationId, bool resetGate)
    {
        if (TryPrepareVerdict(status, operationId, resetGate, out TurnSignal signal))
            CommitPreparedVerdict(in signal);
    }

    private void ParkCompletion(TurnSignal completion)
    {
        if (completion.Kind != TurnSignalKind.RecognitionCompleted)
            throw new ArgumentException("Only a RecognitionCompleted signal can be parked.", nameof(completion));
        if (_parkedCompletion is { } existing && existing.TurnId != completion.TurnId)
            _logger.LogWarning("丢弃过期的单讲识别结果: turnId={TurnId}。", existing.TurnId);

        _parkedCompletion = completion;
        _logger.LogDebug("单讲识别结果已暂存, 等待说话人裁决: turnId={TurnId}, text=\"{Text}\"。", completion.TurnId, completion.Text);
    }

    private void ApplyAuthorizationToParkedCompletion(long turnId)
    {
        TurnSnapshot snapshot = _turnState.Snapshot;
        if (snapshot.TurnId != turnId || _parkedCompletion is not { } parked || parked.TurnId != turnId)
            return;

        if (snapshot.Authorization == TurnAuthorizationStatus.Authorized)
        {
            _parkedCompletion = null;
            _ = _commit.CommitRequired(parked, "single-talk-authorized-recognition");
            return;
        }

        if (snapshot.Authorization.IsDenied())
        {
            _parkedCompletion = null;
            CompleteTurnWithoutResponse(turnId);
        }
    }

    /// <summary>
    /// Ends the current turn with no semantic outcome, mirroring the TurnCompleted path: the Kernel
    /// leaves Listening/Recognizing for Idle and the turn owners release their per-turn context.
    /// </summary>
    private void CompleteTurnWithoutResponse(long turnId)
    {
        _ = _commit.TryCommit(TurnSignal.CancelRequested(turnId, _operations.NextOperationId(), "turn-completed"));
        _bargeIn.CompleteTurn(turnId, endConversationRequested: false);
    }
}
