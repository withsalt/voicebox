using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.AEC.DFSMN.Internal;

internal readonly record struct NearendVadProbabilityObservation(
    float Probability,
    float SmoothedProbability,
    bool IsSpeech,
    long HopIndex,
    AudioSegment Segment = default);
