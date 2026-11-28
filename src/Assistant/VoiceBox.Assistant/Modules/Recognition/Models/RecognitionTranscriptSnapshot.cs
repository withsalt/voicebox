namespace VoiceBox.Assistant.Modules.Recognition.Models;

/// <summary>
/// Assistant-owned immutable snapshot copied from a provider <c>AsrResult</c>. Isolates the
/// recognition module from mutable <c>VoiceBox.Core</c> DTO instances across streaming updates.
/// </summary>
internal readonly record struct RecognitionTranscriptSnapshot(string Text, string? CommittedText, string? UncommittedText, string Language);
