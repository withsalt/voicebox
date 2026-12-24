namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Result of evaluating one independent enrollment confirmation segment through the online speaker scoring and decision policies.</summary>
public readonly record struct SpeakerConfirmationEvaluation(
    bool Passed,
    float Score,
    float Threshold,
    int ObservedWindows,
    int MatchedWindows,
    int RequiredMatches,
    string Reason);
