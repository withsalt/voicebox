namespace VoiceBox.Core.Services.VadService.Models;

/// <summary>
/// Kind of segment-level speech event emitted by <see cref="IVoiceActivityDetectService"/>.
/// </summary>
public enum VadSpeechEventKind
{
    SpeechStarted = 0,
    Speaking = 1,
    SpeechEnded = 2,
}
