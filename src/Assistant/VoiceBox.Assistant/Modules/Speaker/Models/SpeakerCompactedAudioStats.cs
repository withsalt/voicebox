namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Quality and acoustic statistics measured on a compacted speech buffer prior to embedding extraction.</summary>
internal readonly record struct SpeakerCompactedAudioStats(
    int CompactedSamples,
    int TotalActiveSpeechSamples,
    int EchoMaskedSamples,
    float MeanNearEndProbability,
    float RenderActiveRatio,
    float EchoMaskedRatio,
    SpeakerWindowQuality Quality)
{
    public bool HasNearEndProbability => float.IsFinite(MeanNearEndProbability);
}
