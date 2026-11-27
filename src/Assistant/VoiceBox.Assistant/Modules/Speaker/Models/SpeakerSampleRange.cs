namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Half-open sample interval <c>[StartSample, EndSampleExclusive)</c> on the speaker identity timeline.</summary>
internal readonly record struct SpeakerSampleRange(long StartSample, long EndSampleExclusive)
{
    public static SpeakerSampleRange Empty => new(-1, -1);

    public bool IsValid => StartSample >= 0 && EndSampleExclusive > StartSample;

    public long Length => IsValid ? EndSampleExclusive - StartSample : 0;
}
