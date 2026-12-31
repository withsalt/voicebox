namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

internal readonly record struct ActiveNearEndProcessingState(bool HasActiveCapture, bool HasPendingCandidate);