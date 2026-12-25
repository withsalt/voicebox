namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Result of reading runtime speaker evidence facts for one evaluation pass.</summary>
internal readonly record struct SpeakerEvidenceReadSnapshot(
    SpeakerPurposePolicy PurposePolicy,
    SpeakerPurposeCompletionMode CompletionMode,
    SpeakerVerificationReason FailureReason,
    long PriorRunGeneration,
    SpeakerCandidateProgress Progress,
    SpeakerEvidenceSummary Summary,
    float[]? BestCleanOwnerEmbedding = null,
    SpeakerAsNormShadowSummary ShadowAsNorm = default,
    SpeakerInferenceMode RawWindowMode = SpeakerInferenceMode.RawWindow);
