using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Aec.Dfsmn.Internal;

internal readonly record struct NearendVadProbabilityObservation(
    float Probability,
    float SmoothedProbability,
    bool IsSpeech,
    long HopIndex,
    AudioSegment Segment = default);
