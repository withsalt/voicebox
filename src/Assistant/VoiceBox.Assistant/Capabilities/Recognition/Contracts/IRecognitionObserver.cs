using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Recognition.Models;

namespace VoiceBox.Assistant.Capabilities.Recognition.Contracts;

/// <summary>
/// 识别模块单向观测与控制面桥接契约，彻底隔离 Capabilities.Recognition 与 Runtime。
/// <see cref="PublishUserSpeaking"/> 在 <c>_previewLock</c> 外以单发布者串行排空执行，并在关闭/Finish 屏障前完成排空（保障 EO-20），
/// 实现方必须采用无锁、非阻塞、不可重入的事件入队（不得等待或反调 <c>RecognitionPipeline</c>）。
/// </summary>
internal interface IRecognitionObserver
{
    Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken);

    Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken);

    void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples);

    bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker);

    void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args);
}
