namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Immutable snapshot of online TTS competitor prototypes used for echo rejection and orthogonal de-echoing.</summary>
internal sealed record SpeakerCompetitorSnapshot(long Generation, float[] Centroid, IReadOnlyList<float[]> Prototypes)
{
    public static SpeakerCompetitorSnapshot Empty { get; } = new(0, [], []);

    public bool IsUsable => Prototypes.Count > 0 && Centroid.Length > 0;
}
