using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Contracts;

/// <summary>
/// 在线开放集 1:N 多说话人声纹验证契约。
/// 消费 post-AEC/pre-DNR 身份识别抽头（<see cref="IIdentityCaptureSink"/>），对外暴露无阻塞缓存评估、有界等待、候选取消与用户 DTD 条件向量。
/// </summary>
internal interface ISpeakerVerifier : IIdentityCaptureSink, IDisposable
{
    IdentityCaptureDescriptor Descriptor { get; }

    SpeakerDecisionPolicy Policy { get; }

    AudioRetentionRequirement RetentionRequirement { get; }

    Task? EvidenceChanged => null;

    /// <summary>已加载的全部启用声纹用户档案（启动期冻结不可变）。</summary>
    IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; }

    string? ConditioningModelId => null;

    string? ConditioningModelDigest => null;

    /// <summary>查询指定注册用户的说话人条件 DTD 向量；不存在或不可用时返回 false。</summary>
    bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding);

    /// <summary>当 TTS 音色在用户切换时发生变化，清空旧音色的回声竞争原型库以防正交去回声漂移。</summary>
    void ResetEchoCompetitors() { }

    void Start();

    Task StopAsync(CancellationToken cancellationToken = default);

    void SetPlaybackActive(bool active);

    void ObserveNearEndQuality(in ResolvedNearEndQuality quality) { }

    void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged) { }

    SpeakerCandidateId NewCandidateId();

    SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query);

    Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default);

    void Cancel(SpeakerCandidateId candidateId);

    /// <summary>指定用途在首个完整窗口就绪后允许的有界后台推理超时。</summary>
    TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose);
}