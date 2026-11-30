namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Allocation-free summary of speech and echo-masked frames inside a candidate interval.</summary>
internal readonly record struct SpeakerCompactedSpeechMetrics(
    int CompactedSpeechSamples,
    int RawSpeechSamples,
    int EchoMaskedSamples,
    int SilenceSamples,
    bool HasDtdMask);
