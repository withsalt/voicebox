using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Contracts;

/// <summary>
/// Mutable VAD-gate verification-candidate session state. The gate policy may ask for a query or
/// resolve a version, while candidate state remains encapsulated inside the speaker module.
/// </summary>
internal interface ISpeakerVerificationState
{
    bool IsCandidateActive { get; }

    long CurrentVersion { get; }

    void BeginCandidate(SpeakerVerificationPurpose purpose);

    void Reset();

    bool TryBuildQuery(long version, long streamEpoch, long startSample, long endSample, out SpeakerEvidenceQuery query);

    bool TryCompleteQuery(long version, out SpeakerEvidenceQuery query);

    bool IsCurrent(long version);

    bool TryResolve(long version);
}
