using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Composition.Configuration;

/// <summary>语音助手内部调优参数聚合，仅用于构建期测试与离线评测覆盖，不对外暴露。</summary>
internal sealed record AssistantTuning
{
    public static readonly AssistantTuning Default = new();

    public BargeInTuning BargeIn { get; init; } = BargeInTuning.Default;
    public SpeakerTuning Speaker { get; init; } = SpeakerTuning.Default;
}
