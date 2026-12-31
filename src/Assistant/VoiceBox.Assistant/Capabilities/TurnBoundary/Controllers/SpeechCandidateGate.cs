using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;

/// <summary>
/// Idle 监听门槛与 Thinking 阶段打断候选门控。
/// 仅接收只读 <see cref="TurnState"/> 快照值，对 Runtime 与其他能力模块保持零耦合。
/// </summary>
internal sealed class SpeechCandidateGate
{
    private readonly Lock _lock = new();
    private readonly SpeechCandidateAccumulator _accumulator;
    private readonly BargeInConfirmationSettings _thinkingGate;
    private readonly BargeInConfirmationSettings? _listeningGate;
    private SpeechCandidateKind _kind;
    private volatile bool _isCandidateActive;

    public SpeechCandidateGate(SpeechCandidateAccumulator accumulator, BargeInConfirmationSettings thinkingGate, BargeInConfirmationSettings? listeningGate)
    {
        _accumulator = accumulator ?? throw new ArgumentNullException(nameof(accumulator));
        _thinkingGate = thinkingGate;
        _listeningGate = listeningGate;
    }

    public bool IsCandidateActive => _isCandidateActive;

    public bool IsAwaitingSpeaker
    {
        get { lock (_lock) return _accumulator.IsCandidateActive && _kind == SpeechCandidateKind.BargeIn && _accumulator.IsConfirmationMet; }
    }

    public SpeechStartedDecision ObserveSpeechStarted(in TurnState current, bool enableBargeIn, long proposedTurnId)
    {
        lock (_lock)
        {
            AssistantState state = current.ConversationState;
            long activeTurnId = current.TurnId;

            if (state == AssistantState.Idle)
            {
                if (_listeningGate is { } gate)
                {
                    BeginCandidateLocked(activeTurnId, gate, SpeechCandidateKind.Listening);
                    return new SpeechStartedDecision(SpeechStartedDecisionKind.ListeningCandidate, state, state, activeTurnId);
                }

                if (proposedTurnId <= 0)
                    throw new ArgumentOutOfRangeException(nameof(proposedTurnId));

                return new SpeechStartedDecision(SpeechStartedDecisionKind.StartListening, state, AssistantState.Listening, proposedTurnId);
            }

            if (enableBargeIn && state == AssistantState.Thinking)
            {
                BeginCandidateLocked(activeTurnId, _thinkingGate, SpeechCandidateKind.BargeIn);
                return new SpeechStartedDecision(SpeechStartedDecisionKind.BargeInCandidate, state, state, activeTurnId);
            }

            return new SpeechStartedDecision(SpeechStartedDecisionKind.Ignored, state, state, activeTurnId);
        }
    }

    public bool TryObserveCandidateSegment(
        in TurnState current,
        in AudioSegment segment,
        BargeInSpeakerGateStatus speakerGateStatus,
        long proposedTurnId,
        out SpeakingDecision decision)
    {
        lock (_lock)
        {
            decision = default;
            if (!_accumulator.IsCandidateActive)
                return false;

            if (_kind == SpeechCandidateKind.Listening && current.ConversationState != AssistantState.Idle)
            {
                ClearLocked();
                return true;
            }

            if (_kind == SpeechCandidateKind.BargeIn && current.ConversationState != AssistantState.Thinking)
            {
                ClearLocked();
                return false;
            }

            if (!_accumulator.AddSegment(in segment))
                return true;

            decision = ResolveConfirmedLocked(in current, speakerGateStatus, proposedTurnId);
            return true;
        }
    }

    public SpeakingDecision ResolveSpeakerGate(in TurnState current, BargeInSpeakerGateStatus speakerGateStatus, long proposedTurnId)
    {
        lock (_lock)
        {
            if (!_accumulator.IsCandidateActive || _kind != SpeechCandidateKind.BargeIn || !_accumulator.IsConfirmationMet)
                return default;

            if (current.ConversationState != AssistantState.Thinking)
            {
                ClearLocked();
                return default;
            }

            return ResolveConfirmedLocked(in current, speakerGateStatus, proposedTurnId);
        }
    }

    public bool TryDiscardOnSpeechEnded(in TurnState current, TimeSpan duration, out SpeechEndedDecision decision)
    {
        lock (_lock)
        {
            decision = default;
            if (!_accumulator.IsCandidateActive)
                return false;

            double rms = _accumulator.ComputeRms();
            SpeechEndedDecisionKind discardedKind = _kind == SpeechCandidateKind.Listening
                ? SpeechEndedDecisionKind.DiscardedListeningCandidate
                : SpeechEndedDecisionKind.DiscardedBargeInCandidate;
            decision = new SpeechEndedDecision(discardedKind, TurnId: current.TurnId, SpeechDuration: duration, _accumulator.CandidateSamples, rms);
            ClearLocked();
            return true;
        }
    }

    public AudioSegment TakePendingSegmentAndClear()
    {
        lock (_lock)
        {
            AudioSegment segment = _accumulator.TakePendingSegmentAndClear();
            _kind = SpeechCandidateKind.None;
            _isCandidateActive = false;
            return segment;
        }
    }

    public void Clear()
    {
        lock (_lock)
            ClearLocked();
    }

    private SpeakingDecision ResolveConfirmedLocked(in TurnState current, BargeInSpeakerGateStatus speakerGateStatus, long proposedTurnId)
    {
        long samples = _accumulator.CandidateSamples;
        AssistantState state = current.ConversationState;

        if (_kind == SpeechCandidateKind.BargeIn && speakerGateStatus != BargeInSpeakerGateStatus.Match)
        {
            if (speakerGateStatus == BargeInSpeakerGateStatus.Pending)
                return default;

            long rejectedTurnId = current.TurnId;
            ClearLocked();
            return new SpeakingDecision(SpeakingDecisionKind.RejectedBySpeaker, InterruptedTurnId: rejectedTurnId, state, rejectedTurnId, samples);
        }

        if (proposedTurnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(proposedTurnId));

        SpeakingDecisionKind kind = _kind == SpeechCandidateKind.Listening ? SpeakingDecisionKind.ConfirmedListening : SpeakingDecisionKind.ConfirmedBargeIn;
        long interruptedTurnId = _kind == SpeechCandidateKind.Listening ? 0 : _accumulator.InterruptedTurnId;
        return new SpeakingDecision(kind, interruptedTurnId, state, proposedTurnId, samples);
    }

    private void BeginCandidateLocked(long interruptedTurnId, BargeInConfirmationSettings settings, SpeechCandidateKind kind)
    {
        ClearLocked();
        _accumulator.BeginCandidate(interruptedTurnId, settings);
        _kind = kind;
        _isCandidateActive = _accumulator.IsCandidateActive;
    }

    private void ClearLocked()
    {
        _accumulator.Clear();
        _kind = SpeechCandidateKind.None;
        _isCandidateActive = false;
    }
}
