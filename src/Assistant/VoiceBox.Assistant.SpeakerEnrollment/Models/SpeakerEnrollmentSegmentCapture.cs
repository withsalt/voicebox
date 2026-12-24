namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>Raw material of one enrollment segment attempt, collected from the identity tap as contiguous speech runs.</summary>
internal sealed record SpeakerEnrollmentSegmentCapture(
    IReadOnlyList<float[]> SpeechRuns,
    int VadSpeechSamples,
    long TotalCapturedSamples,
    int SpeechSamplesWithRender,
    double NoiseFloorRms,
    int NonSpeechFrameCount)
{
    public int TotalRunSamples
    {
        get
        {
            int total = 0;
            for (int i = 0; i < SpeechRuns.Count; i++)
                total += SpeechRuns[i].Length;
            return total;
        }
    }
}
