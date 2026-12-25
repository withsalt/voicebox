namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Distinguishes how audio for an inference key is prepared from the identity timeline.</summary>
internal enum SpeakerInferenceMode : byte
{
    RawWindow = 0,
    CompactedClean = 1,
    CompactedNearEnd = 2,
    CompetitorRender = 3,
    CompetitorEcho = 4,
    RawLinearAec = 5,
}
