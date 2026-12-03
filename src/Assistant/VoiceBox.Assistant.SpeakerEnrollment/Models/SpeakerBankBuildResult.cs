using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.SpeakerEnrollment;

internal sealed record SpeakerBankBuildResult(
    SpeakerPrototypeBank Bank,
    IReadOnlyList<SpeakerEnrollmentSegmentEmbedding> Retained,
    IReadOnlyList<SpeakerEnrollmentSegmentEmbedding> Discarded,
    double PairwiseMedian,
    double PairwiseP10,
    double WithinSpeakerSpread);
