namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Bank-independent TTS competitor match and optional vector-space orthogonal residual computed
/// once per <c>(embedding, competitorSnapshot)</c> and shared across primary/secondary bank scoring
/// and repeated evaluation polls to avoid redundant AS-Norm cohort scans.
/// </summary>
internal readonly ref struct SpeakerDeEchoContext
{
    public bool HasCompetitor { get; init; }
    public float[]? ClosestCompetitor { get; init; }
    public float BestTtsCosine { get; init; }
    public bool HasOrthogonalResidual { get; init; }
    public ReadOnlySpan<float> OrthogonalResidual { get; init; }
    public float ResidualNorm { get; init; }
    public SpeakerAsNormStats OrthogonalTestStats { get; init; }
}
