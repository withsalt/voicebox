namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>One utterance-level calibration trial carrying an early short-window score and a final score.</summary>
internal readonly record struct SpeakerAsNormEventTrial(float EarlyScore, float FinalScore, bool IsTarget);
