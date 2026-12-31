namespace VoiceBox.Assistant.Capabilities.Response.Models;

/// <summary>后台消息响应回合的执行结果，用于精确区分播完、播前抢占与播中打断（修复 BUG-09）。</summary>
internal enum BackgroundTurnOutcome : byte
{
    Played,
    PreemptedBeforeSpeaking,
    InterruptedDuringPlayback,
}
