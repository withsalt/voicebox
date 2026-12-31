using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Capabilities.Recognition.Models;

internal readonly record struct RecognitionOutcome(
    long TurnId,
    long OperationId,
    RecognitionOutcomeKind Kind,
    string? RawText,
    string Text,
    TimeSpan SpeechDuration,
    AssistantFailure Failure,
    bool AlreadyPublished = false);
