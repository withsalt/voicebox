namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Precomputed enroll-side cohort statistics for one prototype bank's centroid and prototypes.</summary>
internal sealed class SpeakerAsNormBankStats
{
    public SpeakerAsNormBankStats(SpeakerAsNormStats centroidStats, SpeakerAsNormStats[] prototypeStats, string cohortVersion)
    {
        CentroidStats = centroidStats;
        PrototypeStats = prototypeStats;
        CohortVersion = cohortVersion;
    }

    public SpeakerAsNormStats CentroidStats { get; }

    public SpeakerAsNormStats[] PrototypeStats { get; }

    public string CohortVersion { get; }

    public bool IsValid => CentroidStats.IsValid && PrototypeStats.Length >= SpeakerPrototypeBank.MinPrototypes;
}
