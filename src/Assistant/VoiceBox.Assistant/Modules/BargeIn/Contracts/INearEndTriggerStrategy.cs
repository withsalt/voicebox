using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Contracts;

/// <summary>
/// Statically composed playback-interruption trigger strategy. Selected once at module build time
/// so acoustic-only and identity-confirmed compositions never carry each other's unused state,
/// locks or background wait paths.
/// </summary>
internal interface INearEndTriggerStrategy
{
    /// <summary>Evaluates one duplex frame when no capture is active and no confirmation is queued.</summary>
    void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision);

    /// <summary>Called when playback startup guard, runtime stop, or non-direct-feed capture suspends triggering.</summary>
    void OnTriggerSuspended();

    /// <summary>Called when the conversation is not in Speaking or already has a pending candidate.</summary>
    void OnConversationLeftSpeaking();

    /// <summary>Called when playback transport is not currently active.</summary>
    void OnPlaybackInactive();

    /// <summary>Called while the DTD acoustic path-change guard is active during playback.</summary>
    void OnAcousticPathChangeGuard();
}
