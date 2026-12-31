using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>声纹条件 DTD 嵌入向量薄适配器，保持 BargeIn 与 Speaker 能力间零直接引用。</summary>
internal sealed class SpeakerConditioningAdapter(ISpeakerVerifier speaker) : ISpeakerConditioningLookup
{
    private readonly ISpeakerVerifier _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));

    public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        => _speaker.TryGetConditioningEmbedding(userId, out embedding);
}
