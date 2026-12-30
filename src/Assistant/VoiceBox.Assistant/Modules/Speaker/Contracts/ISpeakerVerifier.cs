using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Contracts;

/// <summary>
/// Online open-set 1:N multi-speaker verifier contract. Consumes the post-AEC/pre-DNR identity
/// capture tap (<see cref="ISpeakerCaptureFrameSink"/>) and exposes non-blocking cached evidence
/// evaluation, bounded waiting, candidate cancellation, and per-user DTD conditioning embeddings.
/// </summary>
internal interface ISpeakerVerifier : ISpeakerCaptureFrameSink, IDisposable
{
    SpeakerCaptureDescriptor Descriptor { get; }

    SpeakerDecisionPolicy Policy { get; }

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

    void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality) { }

    void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged) { }

    SpeakerCandidateId NewCandidateId();

    SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query);

    Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default);

    void Cancel(SpeakerCandidateId candidateId);

    /// <summary>Bounded worker wait a purpose tolerates once its first complete window exists.</summary>
    TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose);
}
