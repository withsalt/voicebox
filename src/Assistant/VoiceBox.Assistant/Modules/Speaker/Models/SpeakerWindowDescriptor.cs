namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Read-only runtime facts for one complete hop-aligned candidate window.</summary>
internal readonly record struct SpeakerWindowDescriptor(
    long StartSample,
    long EndSampleExclusive,
    double SpeechRatio,
    bool IsKnownIneligible,
    bool IsSpeechRatioKnown);
