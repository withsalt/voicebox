namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Pure pending-capture activation decision produced by
/// <see cref="Policies.NearEndCapturePlanner.PlanActivation"/>.
/// </summary>
internal readonly record struct NearEndActivationIntent(
    bool CanActivate,
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    bool Rebased,
    bool LocatedVad,
    double SpeechDurationMs)
{
    public static NearEndActivationIntent NotReady => default;

    public static NearEndActivationIntent Activate(
        long streamEpoch,
        long startSample,
        long endSampleExclusive,
        bool rebased,
        bool locatedVad,
        double speechDurationMs)
        => new(true, streamEpoch, startSample, endSampleExclusive, rebased, locatedVad, speechDurationMs);
}
