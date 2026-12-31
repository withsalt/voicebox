namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

/// <summary>按用户 ID 查询说话人条件 DTD 嵌入向量的窄契约，消除 BargeIn 对 Speaker 的跨能力耦合。</summary>
internal interface ISpeakerConditioningLookup
{
    bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding);
}