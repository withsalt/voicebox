namespace VoiceBox.Assistant.Runtime.Publications.Models;

internal readonly record struct PublicationEvent(long Sequence, PublicationEventKind Kind, object? Payload = null, int FromValue = 0, int ToValue = 0);
