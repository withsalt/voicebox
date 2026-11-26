namespace VoiceBox.Assistant.Runtime.Publications.Models;

internal enum PublicationEventKind
{
    StateChanged,
    WakeModeChanged,
    WakeupDetected,
    UserSpoke,
    BargeInValidation,
    Faulted,
    AssistantText,
    AssistantResponseGenerated,
    AssistantReplied,
    WorkerFault,
}
