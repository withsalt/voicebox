namespace VoiceBox.Assistant.Api.Playback;

/// <summary>宿主播报入队请求句柄，用于追踪该条播报的完成或取消状态。</summary>
public sealed class SpeechPlaybackHandle
{
    internal SpeechPlaybackHandle(long requestId, Task completion)
    {
        RequestId = requestId;
        Completion = completion ?? throw new ArgumentNullException(nameof(completion));
    }

    public long RequestId { get; }

    public Task Completion { get; }
}
