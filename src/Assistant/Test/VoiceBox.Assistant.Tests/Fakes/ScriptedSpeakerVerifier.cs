using System.Collections.Concurrent;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ScriptedSpeakerVerifier : ISpeakerVerifier
{
    private readonly TimeSpan _inferenceTimeout;
    private readonly Lock _signalLock = new();
    private TaskCompletionSource<bool> _signal = NewSignal();
    private long _nextCandidateId;
    private int _evaluateCallCount;

    public ScriptedSpeakerVerifier(TimeSpan inferenceTimeout)
    {
        _inferenceTimeout = inferenceTimeout;
        using var service = new FakeSpeakerService();
        var options = new VoiceAssistantSpeakerOptions();
        Policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(true, true, true));
        Descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
    }

    public Func<SpeakerEvidenceQuery, SpeakerVerificationResult>? NextResult { get; set; }
    public ConcurrentBag<SpeakerCandidateId> CancelledCandidates { get; } = [];
    public int EvaluateCallCount => Volatile.Read(ref _evaluateCallCount);
    public IdentityCaptureDescriptor Descriptor { get; }
    public SpeakerDecisionPolicy Policy { get; }
    public AudioRetentionRequirement RetentionRequirement => Policy.RetentionRequirement;
    public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; set; } = [new AssistantUserProfile("owner", "Owner")];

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
    public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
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