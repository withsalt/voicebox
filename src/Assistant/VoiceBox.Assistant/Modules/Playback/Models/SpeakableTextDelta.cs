namespace VoiceBox.Assistant.Modules.Playback.Models;

internal readonly record struct SpeakableTextDelta(string Text, bool ForceSpeechBoundary = false, TaskCompletionSource? SpeechBoundaryCompletion = null);
