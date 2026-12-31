namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

internal readonly record struct MainAudioObservation(
    long Generation,
    long TrackGeneration,
    long StreamEpoch,
    long StartSample,
    long EndSample,
    bool HasDiscontinuity);