namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Closed completion behavior for a speaker verification purpose.</summary>
internal enum SpeakerPurposeCompletionMode
{
    /// <summary>Fixed candidate (Wakeup): allows early rejection and Prefix, ends once geometry is complete, fails closed on overload.</summary>
    FixedCandidate,

    /// <summary>Sliding realtime candidate (BargeInCommand): allows early rejection and Prefix, keeps sliding while open, fails closed on overload.</summary>
    SlidingRealtime,

    /// <summary>Sliding deferred candidate (SingleTalk): waits for candidate exhaustion before rejection, disallows Prefix, defers overload while input is open.</summary>
    SlidingDeferred,
}
