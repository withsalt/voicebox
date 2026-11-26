namespace VoiceBox.Assistant.Kernel.Effects;

internal enum AssistantEffectKind
{
    SetInputGate,
    PrepareRecognition,
    FinishRecognition,
    GenerateResponse,
    CancelResponse,
    StopPlayback,
    PublishStatefulEvent,
    CancelOperation,
    CompleteTurn,
}
