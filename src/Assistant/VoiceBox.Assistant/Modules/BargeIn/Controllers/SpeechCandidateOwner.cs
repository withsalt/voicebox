using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

internal sealed class SpeechCandidateOwner
{
    private readonly object _lock = new();
    private readonly BargeInDetector _detector;
    private readonly BargeInConfirmationSettings _thinkingGate;
    private readonly BargeInConfirmationSettings? _listeningGate;
    private readonly ITurnStateView _turnState;
    private SpeechCandidateKind _kind;

    public SpeechCandidateOwner(BargeInDetector detector, BargeInConfirmationSettings thinkingGate, BargeInConfirmationSettings? listeningGate, ITurnStateView turnState)
    {
        _detector = detector ?? throw new ArgumentNullException(nameof(detector));
        _thinkingGate = thinkingGate;
        _listeningGate = listeningGate;
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
    }

    public bool IsCandidateActive
    {
        get { lock (_lock) return _detector.IsCandidateActive; }
    }

    public bool IsAwaitingSpeaker
    {
        get { lock (_lock) return _detector.IsCandidateActive && _kind == SpeechCandidateKind.BargeIn && _detector.IsConfirmationMet; }
    }

    public SpeechStartedDecision ObserveSpeechStarted(bool enableBargeIn, long proposedTurnId)
    {
        lock (_lock)
            return ObserveSpeechStartedLocked(enableBargeIn, proposedTurnId);
    }

    public bool TryObserveCandidateAudio(ReadOnlySpan<float> audio, BargeInSpeakerGateStatus speakerGateStatus, long proposedTurnId, out SpeakingDecision decision)
    {
        lock (_lock)
        {
            decision = default;
            if (!_detector.IsCandidateActive)
                return false;

            if (_kind == SpeechCandidateKind.Listening && _turnState.ConversationState != AssistantState.Idle)
            {
                ClearLocked();
                return true;
            }
            if (_kind == SpeechCandidateKind.BargeIn && _turnState.ConversationState != AssistantState.Thinking)
            {
                ClearLocked();
                return false;
            }

            if (!_detector.AddAudio(audio))
                return true;

            decision = ResolveConfirmedLocked(speakerGateStatus, proposedTurnId);
            return true;
        }
    }

    public SpeakingDecision ResolveSpeakerGate(BargeInSpeakerGateStatus speakerGateStatus, long proposedTurnId)
    {
        lock (_lock)
        {
            if (!_detector.IsCandidateActive || _kind != SpeechCandidateKind.BargeIn || !_detector.IsConfirmationMet)
                return default;
            if (_turnState.ConversationState != AssistantState.Thinking)
            {
                ClearLocked();
                return default;
            }

            return ResolveConfirmedLocked(speakerGateStatus, proposedTurnId);
        }
    }

    public bool TryDiscardOnSpeechEnded(TimeSpan duration, out SpeechEndedDecision decision)
    {
        lock (_lock)
        {
            decision = default;
            if (!_detector.IsCandidateActive)
                return false;

            double rms = _detector.ComputeRms();
            SpeechEndedDecisionKind discardedKind = _kind == SpeechCandidateKind.Listening
                ? SpeechEndedDecisionKind.DiscardedListeningCandidate
                : SpeechEndedDecisionKind.DiscardedBargeInCandidate;
            decision = new SpeechEndedDecision(
                discardedKind,
                AsrSessionId: null,
                TurnId: _turnState.TurnId,
                SpeechDuration: duration,
                _detector.CandidateSamples,
                rms,
                _detector.CandidateSamples,
                rms,
                DiscardedBargeInDiagnostics: default);
            ClearLocked();
            return true;
        }
    }

    public bool TryMarkConfirmed(SpeechCandidateKind expectedKind)
    {
        lock (_lock)
        {
            if (!_detector.IsCandidateActive || _kind != expectedKind || !_detector.IsConfirmationMet)
                return false;

            _detector.MarkConfirmedKeepingPendingAudio();
            _kind = SpeechCandidateKind.None;
            return true;
        }
    }

    public void Clear()
    {
        lock (_lock)
            ClearLocked();
    }

    public void DrainPendingAudioInto(List<float[]> destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        lock (_lock)
        {
            destination.AddRange(_detector.PendingAudio);
            _detector.ClearPendingAudio();
        }
    }

    private SpeechStartedDecision ObserveSpeechStartedLocked(bool enableBargeIn, long proposedTurnId)
    {
        AssistantState state = _turnState.ConversationState;
        long activeTurnId = _turnState.TurnId;

        if (state == AssistantState.Idle)
        {
            if (_listeningGate is { } gate)
            {
                BeginCandidateLocked(gate, SpeechCandidateKind.Listening);
                return new SpeechStartedDecision(SpeechStartedDecisionKind.ListeningCandidate, state, state, activeTurnId);
            }

            if (proposedTurnId <= 0)
                throw new ArgumentOutOfRangeException(nameof(proposedTurnId));

            return new SpeechStartedDecision(SpeechStartedDecisionKind.StartListening, state, AssistantState.Listening, proposedTurnId);
        }

        // Speaking authorization belongs exclusively to RenderAware DTD + NearEndCoordinator.
        if (enableBargeIn && state == AssistantState.Thinking)
        {
            BeginCandidateLocked(_thinkingGate, SpeechCandidateKind.BargeIn);
            return new SpeechStartedDecision(SpeechStartedDecisionKind.BargeInCandidate, state, state, activeTurnId);
        }

        return new SpeechStartedDecision(SpeechStartedDecisionKind.Ignored, state, state, activeTurnId);
    }

    private SpeakingDecision ResolveConfirmedLocked(BargeInSpeakerGateStatus speakerGateStatus, long proposedTurnId)
    {
        long samples = _detector.CandidateSamples;
        double rms = _detector.ComputeRms();
        BargeInConfirmationSettings settings = _detector.CurrentSettings;
        AssistantState state = _turnState.ConversationState;

        if (_kind == SpeechCandidateKind.BargeIn && speakerGateStatus != BargeInSpeakerGateStatus.Match)
        {
            if (speakerGateStatus == BargeInSpeakerGateStatus.Pending)
                return default;

            long rejectedTurnId = _turnState.TurnId;
            ClearLocked();
            return new SpeakingDecision(
                SpeakingDecisionKind.RejectedBySpeaker,
                AsrSessionId: null,
                ResponseToCancel: null,
                InterruptedTurnId: rejectedTurnId,
                OldState: state,
                TurnId: rejectedTurnId,
                samples,
                rms,
                samples,
                rms,
                settings.MinDurationMs,
                settings.MinRms,
                ConfirmationInitialSuppressionMs: 0,
                ConfirmedBargeInDiagnostics: default);
        }

        if (proposedTurnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(proposedTurnId));

        SpeakingDecisionKind kind = _kind == SpeechCandidateKind.Listening ? SpeakingDecisionKind.ConfirmedListening : SpeakingDecisionKind.ConfirmedBargeIn;
        long interruptedTurnId = _kind == SpeechCandidateKind.Listening ? 0 : _detector.InterruptedTurnId;
        return new SpeakingDecision(
            kind,
            AsrSessionId: null,
            ResponseToCancel: null,
            interruptedTurnId,
            state,
            proposedTurnId,
            samples,
            rms,
            samples,
            rms,
            settings.MinDurationMs,
            settings.MinRms,
            ConfirmationInitialSuppressionMs: 0,
            ConfirmedBargeInDiagnostics: default);
    }

    private void BeginCandidateLocked(BargeInConfirmationSettings settings, SpeechCandidateKind kind)
    {
        ClearLocked();
        _detector.BeginCandidate(_turnState.TurnId, settings);
        _kind = kind;
    }

    private void ClearLocked()
    {
        _detector.Clear();
        _kind = SpeechCandidateKind.None;
    }
}
