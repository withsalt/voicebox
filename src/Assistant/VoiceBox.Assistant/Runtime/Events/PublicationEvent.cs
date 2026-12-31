namespace VoiceBox.Assistant.Runtime.Events;

internal readonly record struct PublicationEvent(
    PublicationEventKind Kind,
    object? Payload = null,
    int FromValue = 0,
    int ToValue = 0,
    long TurnId = 0,
    TaskCompletionSource? DrainCompletion = null);
