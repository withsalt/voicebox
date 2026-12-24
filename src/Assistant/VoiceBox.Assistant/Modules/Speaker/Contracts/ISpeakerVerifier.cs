using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Contracts;

/// <summary>
/// Online owner-speaker verifier contract. Consumes the post-AEC/pre-DNR identity capture tap
/// (<see cref="ISpeakerCaptureFrameSink"/>) and exposes non-blocking cached evidence evaluation,
/// bounded waiting, and candidate cancellation to wakeup, barge-in, and VAD speaker gates.
/// </summary>
internal interface ISpeakerVerifier : ISpeakerCaptureFrameSink, IDisposable
{
    SpeakerCaptureDescriptor Descriptor { get; }

    SpeakerVerificationPolicy Policy { get; }

    Task? EvidenceChanged => null;

    ReadOnlyMemory<float> OwnerConditioningEmbedding => ReadOnlyMemory<float>.Empty;

    string? OwnerConditioningModelId => null;

    string? OwnerConditioningModelDigest => null;

    int OwnerConditioningWindowMs => 0;

    void Start();

    Task StopAsync(CancellationToken cancellationToken = default);

    void SetPlaybackActive(bool active);

    void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality) { }

    void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged) { }

    SpeakerCandidateId NewCandidateId();

    SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query);

    Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default);

    void Cancel(SpeakerCandidateId candidateId);

    /// <summary>Bounded worker wait a purpose tolerates once its first complete window exists.</summary>
    TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose);
}
