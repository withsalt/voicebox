namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Per-hop near-end and residual-echo observation pushed from the render-aware DTD pipeline onto the
/// speaker timeline. Pure value type; carries no audio references or detector handles.
/// </summary>
internal readonly record struct SpeakerNearEndFrameQuality(
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    float NearEndProbability,
    bool IsNearEndSpeech,
    bool IsEchoLike,
    float PostAecRenderCorrelation);
