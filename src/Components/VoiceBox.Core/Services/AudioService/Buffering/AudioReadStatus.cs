namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Outcome of reading samples or computing metrics from an <see cref="AudioTrack"/>.
/// </summary>
public enum AudioReadStatus
{
    /// <summary>The requested range was read cleanly on the expected timeline.</summary>
    Ok = 0,

    /// <summary>The track currently has no data or the reader has caught up to the track tail.</summary>
    Empty = 1,

    /// <summary>The requested start position has already been overwritten by newer audio.</summary>
    Overrun = 2,

    /// <summary>The track is now on a different stream epoch than requested.</summary>
    EpochChanged = 3,

    /// <summary>The track timeline reset or experienced a discontinuity since the reader's bound generation.</summary>
    Discontinuity = 4,

    /// <summary>The requested segment is invalid, unpositioned, or extends past the current track tail.</summary>
    OutOfRange = 5,
}
