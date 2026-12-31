namespace VoiceBox.Assistant.Runtime.Context;

internal enum ControlDequeueKind : byte
{
    Stop,
    TerminalFault,
    Critical,
    NormalMessage,
    Barrier,
}
