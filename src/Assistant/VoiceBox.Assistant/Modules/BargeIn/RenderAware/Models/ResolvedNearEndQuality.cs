namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

/// <summary>
/// Per-hop near-end and causal-echo metadata emitted when a pending render-aware DTD observation
/// finishes post-AEC evidence resolution. Keeps each hop's timeline range, model probability,
/// and echo verdict aligned to the same sample interval.
/// </summary>
internal readonly record struct ResolvedNearEndQuality(
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    float NearEndProbability,
    bool IsNearEndSpeech,
    bool IsEchoLike);
