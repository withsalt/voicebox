namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Closed outcome kind produced by <see cref="Policies.SpeakerDecisionPolicy"/>.</summary>
internal enum SpeakerEvaluationDecisionKind
{
    Final,
    WaitForAudio,
    NeedsInference,
}
