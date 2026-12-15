using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class VadSpeakerGateConcurrencyTests
{
    [Fact]
    public async Task ConcurrentEvaluateCompleteAndReset_MaintainsConsistentStateWithoutExceptions()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var locator = new FixedTimelineLocator();
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, locator, NullLogger.Instance);
        float[] chunk = new float[1600];

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        Task worker1 = Task.Run(() =>
        {
            for (int i = 0; i < 250 && !cts.IsCancellationRequested; i++)
            {
                gate.BeginCandidate(i % 2 == 0 ? SpeakerVerificationPurpose.BargeInCommand : SpeakerVerificationPurpose.SingleTalk);
                _ = gate.Evaluate(chunk);
                if (i % 50 == 0)
                    gate.CompleteInput(TimeSpan.FromMilliseconds(100));
            }
        });

        Task worker2 = Task.Run(() =>
        {
            for (int i = 0; i < 250 && !cts.IsCancellationRequested; i++)
            {
                _ = gate.HasActiveCandidate;
                _ = gate.ActivePurpose;
                _ = gate.LastDeniedStatus;
                gate.Reset();
            }
        });

        await Task.WhenAll(worker1, worker2);
        Assert.False(cts.IsCancellationRequested);
        gate.Reset();
        await tasks.WaitForCompletionAsync();

        Assert.False(gate.HasActiveCandidate);
        Assert.Null(gate.ActivePurpose);
    }

    [Fact]
    public async Task CompleteInput_ResetCancelsWaitForDecisionToken_AndDropsStaleVerdict()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        var waitEntered = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending, waitEntered: waitEntered);
        var locator = new FixedTimelineLocator();
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, locator, NullLogger.Instance);

        gate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
        Assert.Equal(BargeInSpeakerGateStatus.Pending, gate.Evaluate(new float[1600]));

        gate.CompleteInput(TimeSpan.FromMilliseconds(100));
        CancellationToken waitToken = await waitEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Reset before the async wait resolves: must cancel waitToken (preventing re-schedule!) and submit no verdict.
        gate.Reset();
        Assert.True(waitToken.IsCancellationRequested);
        await tasks.WaitForCompletionAsync();

        Assert.False(mailbox.TryReadCriticalForTest(out _));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, gate.LastDeniedStatus);
    }

    [Fact]
    public async Task Evaluate_AfterCompleteInput_PreservesInputCompleteFlag()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var locator = new FixedTimelineLocator();
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, locator, NullLogger.Instance);

        gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.Equal(BargeInSpeakerGateStatus.Pending, gate.Evaluate(new float[1600]));
        Assert.False(verifier.LastEvaluatedQuery.InputComplete);

        gate.CompleteInput(TimeSpan.FromMilliseconds(100));
        Assert.True(verifier.LastEvaluatedQuery.InputComplete);

        // Trailing Evaluate while CompleteInput wait is active must NOT clobber InputComplete back to false.
        _ = gate.Evaluate(new float[1600]);
        Assert.True(verifier.LastEvaluatedQuery.InputComplete);

        gate.Reset();
        await tasks.WaitForCompletionAsync();
    }

    [Fact]
    public void TryConsumeVerdict_RejectsStaleGenerationAfterResetAndNewCandidate()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var locator = new FixedTimelineLocator();
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, locator, NullLogger.Instance);

        long gen1 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen1 > 0);
        gate.Reset();

        // Stale verdict from gen1 after Reset must be rejected.
        Assert.False(gate.TryConsumeVerdict(gen1));

        // Even after a new candidate gen2 starts, gen1 must still be rejected and gen2 stays intact.
        long gen2 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen2 > gen1);
        Assert.False(gate.TryConsumeVerdict(gen1));
        Assert.True(gate.TryConsumeVerdict(gen2));
        Assert.False(gate.TryConsumeVerdict(gen2));
    }

    private sealed class FixedTimelineLocator : ISpeechTimelineLocator
    {
        private long _cursor;

        public bool TryLocate(ReadOnlySpan<float> speechChunk, out long streamEpoch, out long startSample, out long endSampleExclusive)
        {
            streamEpoch = 1;
            long start = Interlocked.Add(ref _cursor, speechChunk.Length) - speechChunk.Length;
            startSample = start;
            endSampleExclusive = start + speechChunk.Length;
            return true;
        }
    }

    private sealed class StubSpeakerVerifier : ISpeakerVerifier
    {
        private readonly SpeakerVerificationStatus _syncStatus;
        private readonly TaskCompletionSource<CancellationToken>? _waitEntered;
        private long _candidateId;

        public StubSpeakerVerifier(SpeakerVerificationStatus syncStatus, TaskCompletionSource<CancellationToken>? waitEntered = null)
        {
            _syncStatus = syncStatus;
            _waitEntered = waitEntered;
            using var service = new FakeSpeakerService();
            var options = new VoiceAssistantSpeakerOptions();
            options.Confirmation.Enable = true;
            Policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, true));
            Descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        }

        public SpeakerCaptureDescriptor Descriptor { get; }
        public SpeakerVerificationPolicy Policy { get; }
        public SpeakerEvidenceQuery LastEvaluatedQuery { get; private set; }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _candidateId));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(2);
        public void Dispose() { }

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            LastEvaluatedQuery = query;
            return _syncStatus == SpeakerVerificationStatus.Pending
                ? SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForInference)
                : new SpeakerVerificationResult(_syncStatus, 0.9f, 0.65f, query.StreamEpoch, query.CandidateStartSample, query.CandidateEndSampleExclusive, SpeakerVerificationReason.None);
        }

        public async Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
        {
            _waitEntered?.TrySetResult(cancellationToken);
            if (_waitEntered is not null)
                await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken).ConfigureAwait(false);
            return new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.9f,
                0.65f,
                query.StreamEpoch,
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                SpeakerVerificationReason.None);
        }
    }
}
