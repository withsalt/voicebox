namespace VoiceBox.Assistant.Kernel.Effects;

internal enum AssistantEffectKind
{
    PrepareRecognition,
    FinishRecognition,
    GenerateResponse,
    CancelResponse,
    StopPlayback,
    PublishStatefulEvent,
    CancelOperation,
    CompleteTurn,
}
