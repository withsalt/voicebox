using System.Collections.Concurrent;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerCandidateSessionTests
{
    [Fact]
    public void UpsertAnchored_ReusesCandidateAndEnforcesPerWindowAndCompletionDeadlines()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(300));
        var session = new SpeakerCandidateSession(verifier, clock);

        // 1. Same purpose + stream epoch reuses candidate ID and generation; pending window deadline does not extend on repeat polls.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        long gen1 = session.UpsertAnchored(new SpeakerCandidateSession.Anchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 4000));
        SpeakerCandidateId cid1 = session.CandidateId;
        Assert.True(session.TryEvaluate(gen1, out SpeakerCandidateSession.Evaluation eval1, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, eval1.Result.Status);

        clock.Advance(TimeSpan.FromMilliseconds(200));
        long gen2 = session.UpsertAnchored(new SpeakerCandidateSession.Anchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 5600));
        Assert.Equal(gen1, gen2);
        Assert.Equal(cid1, session.CandidateId);
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateSession.Evaluation eval2, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, eval2.Result.Status);
        Assert.Equal(TimeSpan.FromMilliseconds(100), eval2.RemainingInferenceBudget);

        // 2. Advancing to a different pending window refreshes the per-window budget.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 2000, windowEnd: 6000);
        clock.Advance(TimeSpan.FromMilliseconds(200));
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateSession.Evaluation evalNewWindow, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalNewWindow.Result.Status);
        Assert.Equal(TimeSpan.FromMilliseconds(300), evalNewWindow.RemainingInferenceBudget);

        // 3. Exceeding the new window's budget turns Pending into Unavailable(InferenceTimeout).
        clock.Advance(TimeSpan.FromMilliseconds(300));
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateSession.Evaluation evalTimeout, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, evalTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, evalTimeout.Result.Reason);

        session.Reset();
        Assert.Contains(cid1, verifier.CancelledCandidates);

        // 4. Non-WaitingForInference Pending on a sealed candidate with enforceCompleteBudget=true still expires after budget.
        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        long gen3 = session.UpsertAnchored(new SpeakerCandidateSession.Anchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 6400, InputComplete: true));
        Assert.True(session.TryEvaluate(gen3, out SpeakerCandidateSession.Evaluation sealedWait1, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, sealedWait1.Result.Status);

        clock.Advance(TimeSpan.FromMilliseconds(300));
        Assert.True(session.TryEvaluate(gen3, out SpeakerCandidateSession.Evaluation sealedTimeout, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, sealedTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, sealedTimeout.Result.Reason);
    }

    [Fact]
    public void SingleTalk_BeforeInputComplete_SuppressesTransientUnavailableAndTimeout_UntilSealed()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(200));
        var session = new SpeakerCandidateSession(verifier, clock);

        long gen = session.Begin(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(session.TryExtendContiguousRange(gen, streamEpoch: 1, startSample: 0, endSampleExclusive: 4000, out bool rangeInvalid));
        Assert.False(rangeInvalid);

        // Transient Unavailable before InputComplete folds to Pending.
        verifier.NextResult = q => SpeakerVerificationResult.Unavailable(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation evalUnavail));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalUnavail.Result.Status);

        // WaitingForInference before InputComplete never times out.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation evalPending1));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalPending1.Result.Status);
        clock.Advance(TimeSpan.FromSeconds(10));
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation evalPending2));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalPending2.Result.Status);

        // Once sealed (InputComplete=true), per-window inference timeout applies normally.
        Assert.True(session.TryCompleteInput(out long sealedGen, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery sealedQuery));
        Assert.Equal(gen, sealedGen);
        Assert.Equal(SpeakerVerificationPurpose.SingleTalk, purpose);
        Assert.True(hasRange);
        Assert.True(sealedQuery.InputComplete);

        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation sealedPending));
        Assert.Equal(SpeakerVerificationStatus.Pending, sealedPending.Result.Status);
        clock.Advance(TimeSpan.FromMilliseconds(200));
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation sealedTimeout));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, sealedTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, sealedTimeout.Result.Reason);
    }

    [Fact]
    public async Task StreamingWait_UpgradesInfiniteWaitToFiniteBudget_ReEvaluatesOnPulse_AndCachesFinalVerdict()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(500));
        var session = new SpeakerCandidateSession(verifier, clock);

        SpeakerCandidateId cid = verifier.NewCandidateId();
        var anchor = new SpeakerCandidateSession.Anchor(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: 3200,
            MaxEndSampleExclusive: 32000,
            OwnerTurnId: 7);
        long gen = session.BeginDeferred(cid, in anchor, out SpeakerCandidateSession.Retirement initialRetirement);
        Assert.True(initialRetirement.IsEmpty);

        // Step 1: Pending(WaitingForEvidence) arms an infinite wait; duplicate infinite arm is rejected (single-flight).
        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        Task signal1 = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval1));
        Assert.Equal(Timeout.InfiniteTimeSpan, eval1.RemainingInferenceBudget);
        Assert.True(session.TryStartStreamingWait(gen, signal1, eval1.RemainingInferenceBudget, CancellationToken.None, out Task<SpeakerCandidateSession.Evaluation?> infiniteWait));
        Assert.False(session.TryStartStreamingWait(gen, signal1, Timeout.InfiniteTimeSpan, CancellationToken.None, out _));

        // Step 2: Frame extends range and transitions to WaitingForInference (finite budget) -> upgrades wait and cancels infinite wait automatically.
        Assert.True(session.TryExtendRange(gen, streamEpoch: 1, endSampleExclusive: 6400, hasDiscontinuity: false, out bool invalidFrame));
        Assert.False(invalidFrame);
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Task signal2 = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval2));
        Assert.Equal(TimeSpan.FromMilliseconds(500), eval2.RemainingInferenceBudget);

        Assert.True(session.TryStartStreamingWait(gen, signal2, eval2.RemainingInferenceBudget, CancellationToken.None, out Task<SpeakerCandidateSession.Evaluation?> finiteWait));
        Assert.Null(await infiniteWait.WaitAsync(TimeSpan.FromSeconds(2)));

        // Step 3: Pulse EvidenceChanged with Match -> finiteWait resolves with final Match.
        verifier.NextResult = q => new SpeakerVerificationResult(SpeakerVerificationStatus.Match, 0.91f, 0.65f, q.StreamEpoch, q.CandidateStartSample, q.CandidateEndSampleExclusive, SpeakerVerificationReason.HighConfidenceMatch, CandidateId: q.CandidateId);
        verifier.PulseEvidenceChanged();

        SpeakerCandidateSession.Evaluation? outcome = await finiteWait.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.NotNull(outcome);
        Assert.Equal(gen, outcome.Value.Generation);
        Assert.Equal(7, outcome.Value.OwnerTurnId);
        Assert.Equal(SpeakerVerificationStatus.Match, outcome.Value.Result.Status);

        // Step 4: Subsequent TryExtendRange does not mutate finalized candidate, and TryEvaluate returns cached final verdict without re-calling verifier.
        Assert.True(session.TryExtendRange(gen, streamEpoch: 1, endSampleExclusive: 9600, hasDiscontinuity: false, out bool afterFinalInvalid));
        Assert.False(afterFinalInvalid);
        Assert.True(session.TryGetSnapshot(gen, out SpeakerCandidateSession.Snapshot snap));
        Assert.Equal(6400, snap.EndSampleExclusive);

        int callsBefore = verifier.EvaluateCallCount;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation cachedEval));
        Assert.Equal(SpeakerVerificationStatus.Match, cachedEval.Result.Status);
        Assert.Equal(callsBefore, verifier.EvaluateCallCount);

        // Step 5: ResetDeferred(cancelCandidate: false) clears accepted session without cancelling the authorized candidate ID.
        SpeakerCandidateSession.Retirement acceptRetirement = session.ResetDeferred(cancelCandidate: false);
        Assert.True(acceptRetirement.CancelledCandidate.IsNone);
        acceptRetirement.Execute(verifier);
        Assert.DoesNotContain(cid, verifier.CancelledCandidates);
    }

    [Fact]
    public async Task StreamingWait_ResetDeferred_CancelsActiveWaitAndRetiresCandidateOutsideLock()
    {
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromSeconds(5));
        var session = new SpeakerCandidateSession(verifier);

        SpeakerCandidateId cid = verifier.NewCandidateId();
        var anchor = new SpeakerCandidateSession.Anchor(SpeakerVerificationPurpose.BargeInCommand, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 4000, MaxEndSampleExclusive: 32000, OwnerTurnId: 3);
        long gen = session.BeginDeferred(cid, in anchor, out _);

        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Task signal = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval));
        Assert.True(session.TryStartStreamingWait(gen, signal, eval.RemainingInferenceBudget, CancellationToken.None, out Task<SpeakerCandidateSession.Evaluation?> waitTask));

        // ResetDeferred captures retirement without executing external cancellation yet.
        SpeakerCandidateSession.Retirement retirement = session.ResetDeferred();
        Assert.False(session.IsActive);
        Assert.Equal(cid, retirement.CancelledCandidate);
        Assert.NotNull(retirement.WaitToCancel);
        Assert.DoesNotContain(cid, verifier.CancelledCandidates);

        retirement.Execute(verifier);
        Assert.Contains(cid, verifier.CancelledCandidates);
        Assert.Null(await waitTask.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public void WakeupSessionGate_WithSpeakerVerifier_AuthorizesDeniesAndTimesOutViaUnifiedSession()
    {
        var clock = new ManualTimeProvider();
        using var wakeupService = new TriggerableWakeupService();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(200));
        using var gate = new WakeupSessionGate(
            wakeupService,
            preRollSamples: 8000,
            idleTimeout: TimeSpan.FromSeconds(10),
            sampleRate: 16000,
            channels: 1,
            speakerLeadInMs: 50,
            verifier,
            clock,
            wakeupStrongScoreMargin: 15,
            postTriggerEvidenceSamples: 0,
            NullLogger.Instance);
        gate.Start();

        float[] frameAudio = new float[1600];
        long cursor = 0;
        ProcessedCaptureFrame NextFrame()
        {
            long start = cursor;
            cursor += frameAudio.Length;
            return new ProcessedCaptureFrame(new CaptureRange(StreamEpoch: 1, 1, 1, start, cursor, clock.GetTimestamp()), 16000, 1, frameAudio, DelaySamples: 0, HasDiscontinuity: false);
        }

        // Case 1: Pending on wake frame -> Match on next frame -> enters ContinuousConversation.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 1600);
        wakeupService.TriggerOnNextFeed(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision pendingDecision = gate.OnAudio(NextFrame());
        Assert.Null(pendingDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);

        verifier.NextResult = q => new SpeakerVerificationResult(SpeakerVerificationStatus.Match, 0.92f, 0.65f, q.StreamEpoch, q.CandidateStartSample, q.CandidateEndSampleExclusive, SpeakerVerificationReason.HighConfidenceMatch, CandidateId: q.CandidateId);
        WakeupAudioDecision matchDecision = gate.OnAudio(NextFrame());
        Assert.NotNull(matchDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Return to wake word mode for Case 2 (Mismatch).
        _ = gate.ReturnToWakeWord();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        verifier.NextResult = q => new SpeakerVerificationResult(SpeakerVerificationStatus.Mismatch, 0.2f, 0.65f, q.StreamEpoch, q.CandidateStartSample, q.CandidateEndSampleExclusive, SpeakerVerificationReason.MajorityMismatch, CandidateId: q.CandidateId);
        wakeupService.TriggerOnNextFeed(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision deniedDecision = gate.OnAudio(NextFrame());
        Assert.Null(deniedDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);

        // Case 3: Stuck WaitingForInference expires via bounded timeout and rejects wakeup.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: q.CandidateStartSample, windowEnd: q.CandidateEndSampleExclusive);
        wakeupService.TriggerOnNextFeed(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision timeoutWait = gate.OnAudio(NextFrame());
        Assert.Null(timeoutWait.Wakeup);
        int cancelledBefore = verifier.CancelledCandidates.Count;

        clock.Advance(TimeSpan.FromMilliseconds(250));
        WakeupAudioDecision timeoutExpired = gate.OnAudio(NextFrame());
        Assert.Null(timeoutExpired.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.True(verifier.CancelledCandidates.Count > cancelledBefore);
    }

    private static SpeakerVerificationResult PendingWithWindow(SpeakerEvidenceQuery q, long windowStart, long windowEnd)
        => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForInference) with
        {
            PendingWindowStartSample = windowStart,
            PendingWindowEndSampleExclusive = windowEnd,
        };

    private sealed class ManualTimeProvider : TimeProvider
    {
        private long _timestampTicks = TimeSpan.TicksPerSecond;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Volatile.Read(ref _timestampTicks);

        public void Advance(TimeSpan delta) => Interlocked.Add(ref _timestampTicks, delta.Ticks);
    }

    private sealed class TriggerableWakeupService : IWakeupService
    {
        private WakeupEventArgs? _queued;

        public bool IsListening { get; private set; }
        public event EventHandler<WakeupEventArgs>? WakeupDetected;
        public void Start() => IsListening = true;
        public void Stop() => IsListening = false;
        public void TriggerOnNextFeed(WakeupEventArgs args) => _queued = args;

        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            if (_queued is not { } args)
                return;
            _queued = null;
            WakeupDetected?.Invoke(this, args);
        }

        public void Dispose() { }
    }

    private sealed class ScriptedSpeakerVerifier : ISpeakerVerifier
    {
        private readonly TimeSpan _inferenceTimeout;
        private readonly object _signalLock = new();
        private TaskCompletionSource<bool> _signal = NewSignal();
        private long _nextCandidateId;
        private int _evaluateCallCount;

        public ScriptedSpeakerVerifier(TimeSpan inferenceTimeout)
        {
            _inferenceTimeout = inferenceTimeout;
            using var service = new FakeSpeakerService();
            var options = new VoiceAssistantSpeakerOptions();
            Policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(true, true, true));
            Descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        }

        public Func<SpeakerEvidenceQuery, SpeakerVerificationResult>? NextResult { get; set; }
        public ConcurrentBag<SpeakerCandidateId> CancelledCandidates { get; } = [];
        public int EvaluateCallCount => Volatile.Read(ref _evaluateCallCount);
        public SpeakerCaptureDescriptor Descriptor { get; }
        public SpeakerDecisionPolicy Policy { get; }
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        {
            embedding = ReadOnlyMemory<float>.Empty;
            return false;
        }

        public Task? EvidenceChanged
        {
            get { lock (_signalLock) return _signal.Task; }
        }

        public void PulseEvidenceChanged()
        {
            TaskCompletionSource<bool> prev;
            lock (_signalLock)
            {
                prev = _signal;
                _signal = NewSignal();
            }

            prev.TrySetResult(true);
        }

        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));
        public void Cancel(SpeakerCandidateId candidateId) => CancelledCandidates.Add(candidateId);
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _inferenceTimeout;
        public void Dispose() { }

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            Interlocked.Increment(ref _evaluateCallCount);
            return NextResult is not null
                ? NextResult(query)
                : SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForEvidence);
        }

        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(Evaluate(in query));

        private static TaskCompletionSource<bool> NewSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);
    }
}
