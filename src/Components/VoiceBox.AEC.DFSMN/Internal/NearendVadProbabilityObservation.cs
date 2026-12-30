using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.AEC.DFSMN.Internal;

internal readonly record struct NearendVadProbabilityObservation(
    float Probability,
    float SmoothedProbability,
    bool IsSpeech,
    long HopIndex,
    AudioSegment Segment = default);
