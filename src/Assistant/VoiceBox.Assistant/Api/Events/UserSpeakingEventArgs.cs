using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

/// <summary>
/// Real-time cumulative recognition snapshot emitted while the user is speaking.
/// <see cref="Text"/> is a cumulative, revisable snapshot of the current utterance rather than an
/// incremental delta; later events may revise earlier text and never trigger state transitions.
/// When online speaker verification is enabled, snapshots are withheld until speaker
/// identification succeeds and discarded if rejected.
/// The final confirmed utterance is delivered by <see cref="VoiceAssistant.UserSpoke"/>.
/// </summary>
public sealed class UserSpeakingEventArgs : EventArgs
{
    /// <summary>Cumulative sanitized transcript text recognized so far for the current utterance.</summary>
    public required string Text { get; init; }

    /// <summary>Optional provider-reported committed prefix when available.</summary>
    public string? CommittedText { get; init; }

    /// <summary>Optional provider-reported uncommitted suffix when available.</summary>
    public string? UncommittedText { get; init; }

    /// <summary>Optional provider-reported language tag, or an empty string when unspecified.</summary>
    public string Language { get; init; } = string.Empty;

    /// <summary>本轮已确认归属的说话人身份。</summary>
    public AssistantSpeakerInfo Speaker { get; init; } = AssistantSpeakerInfo.Default;
}
