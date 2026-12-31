using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// <see cref="SerializedVadExecutor"/> 的窄生命周期观察者，用于将 VAD 重置、重放与实时送帧边界
/// 桥接到上游音频路由与端点桥接层，保持执行器本身零能力依赖。
/// </summary>
internal interface IVadExecutionObserver
{
    bool IsReplayCurrent(long replayToken);

    void OnBeforeVadReset();

    void OnDiscontinuityReset();

    bool TryBeginReplay(in VadReplayRequest request, in AudioSegment effectiveReplay, out WakeupFollowUp boundFollowUp);

    void OnReplayFeedEnded(long replayToken);

    void OnReplayCompleted(in VadReplayRequest request, in AudioSegment effectiveReplay, in WakeupFollowUp boundFollowUp);

    void OnReplayDropped(long replayToken);

    VadLiveFeedDirective EvaluateLiveFeed(in VadLiveSegment segment) => VadLiveFeedDirective.Feed;

    void OnCaptureInterruptedAfterReset() { }

    void OnBeforeLiveFeed(in VadLiveSegment segment);

    void OnAfterLiveFeed(in VadLiveSegment segment, bool fed);

    void OnStateCleared();
}
