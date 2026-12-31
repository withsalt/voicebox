namespace VoiceBox.Assistant.Runtime.AudioPipeline;

internal enum VadWorkKind : byte
{
    ResetOnly,
    Replay,
    LiveSegment,
}
