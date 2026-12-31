namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>统一近端语音质量观测值对象（同时供 BargeIn DTD 与 Speaker 质量门控消费，零重复类型）。</summary>
internal readonly record struct ResolvedNearEndQuality(
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    float NearEndProbability,
    bool IsNearEndSpeech,
    bool IsEchoLike);
