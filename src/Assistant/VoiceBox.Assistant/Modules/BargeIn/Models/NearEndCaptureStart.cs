namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Closed capture-start descriptor carried on a confirmation lease: either <see cref="Ready"/> with
/// an immediate pre-roll snapshot, or <see cref="Pending"/> awaiting main-timeline / VAD arrival.
/// </summary>
internal readonly record struct NearEndCaptureStart
{
    private NearEndCaptureStart(NearEndCapturePlan plan, ActiveNearEndPreRollSelection selection, IReadOnlyList<float[]> initialAudio)
    {
        Plan = plan;
        Selection = selection;
        InitialAudio = initialAudio;
    }

    public NearEndCapturePlan Plan { get; }

    public ActiveNearEndPreRollSelection Selection { get; }

    public IReadOnlyList<float[]> InitialAudio { get; }

    public bool IsReady => Plan.Ready;

    public static NearEndCaptureStart Ready(NearEndCapturePlan plan, ActiveNearEndPreRollSelection selection, IReadOnlyList<float[]> initialAudio)
    {
        ArgumentNullException.ThrowIfNull(initialAudio);
        return new NearEndCaptureStart(plan with { Ready = true }, selection, initialAudio);
    }

    public static NearEndCaptureStart Pending(NearEndCapturePlan plan, ActiveNearEndPreRollSelection selection)
        => new(plan with { Ready = false }, selection, []);
}
