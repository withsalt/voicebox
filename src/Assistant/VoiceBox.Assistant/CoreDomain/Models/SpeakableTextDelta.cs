namespace VoiceBox.Assistant.CoreDomain.Models;

internal readonly record struct SpeakableTextDelta(string Text, bool ForceSpeechBoundary = false, TaskCompletionSource? SpeechBoundaryCompletion = null);
