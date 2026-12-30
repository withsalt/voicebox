using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Owns the barge-in data plane's reset, dynamic per-turn speaker-conditioned DTD binding,
/// and fault convergence.
/// </summary>
internal sealed class BargeInDataPlaneController
{
    private readonly IPlaybackBargeInDetector? _detector;
    private readonly ISpeakerVerifier? _speaker;
    private readonly ControlMailbox _mailbox;
    private readonly IRuntimeLivenessView _liveness;
    private string? _conditionedUserId;
    private Exception? _fatalFault;

    public BargeInDataPlaneController(
        IPlaybackBargeInDetector? detector,
        ControlMailbox mailbox,
        IRuntimeLivenessView liveness,
        ISpeakerVerifier? speaker = null,
        string? initialConditionedUserId = null)
    {
        _detector = detector;
        _speaker = speaker;
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _liveness = liveness ?? throw new ArgumentNullException(nameof(liveness));
        _conditionedUserId = initialConditionedUserId;
    }

    public Exception? FatalFault => Volatile.Read(ref _fatalFault);

    /// <summary>
    /// Binds the active speaking turn's user conditioning embedding into <c>speaker_conditioned_dtd</c>
    /// so the active speaker enjoys millisecond <c>FastConfirm</c>, while other enrolled speakers
    /// seamlessly fall through to 1:N <c>StreamingSpeakerLane</c> identification.
    /// </summary>
    public void SetActiveSpeakerConditioning(string? userId)
    {
        if (_detector is null || !_detector.SupportsSpeakerConditioning)
            return;

        try
        {
            if (_speaker is not null
                && !string.IsNullOrEmpty(userId)
                && _speaker.TryGetConditioningEmbedding(userId, out ReadOnlyMemory<float> embedding)
                && !embedding.IsEmpty)
            {
                if (!string.Equals(_conditionedUserId, userId, StringComparison.Ordinal))
                {
                    _detector.SetSpeakerEmbedding(embedding.Span);
                    _conditionedUserId = userId;
                }
                _detector.ResetSpeakerState();
                // Always clear accumulated decision windows across speaker changes so a previous user's
                // target-DTD evidence can never trigger a spurious FastConfirm attributed to the new user.
                _detector.ResetDecisionState();
                return;
            }

            _detector.ClearSpeakerEmbedding();
            _detector.ResetDecisionState();
            _conditionedUserId = null;
        }
        catch (ObjectDisposedException) when (_liveness.IsStopping)
        {
        }
        catch (Exception ex)
        {
            HandleFatalDetectorFault(ex);
        }
    }

    public void ResetDecisionState()
    {
        if (_detector is null)
            return;

        try
        {
            _detector.ResetDecisionState();
        }
        catch (ObjectDisposedException) when (_liveness.IsStopping)
        {
        }
        catch (Exception ex)
        {
            HandleFatalDetectorFault(ex);
        }
    }

    public void HandleFatalDetectorFault(Exception exception)
    {
        ArgumentNullException.ThrowIfNull(exception);
        if (Interlocked.CompareExchange(ref _fatalFault, exception, null) is not null)
            return;

        _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-006", "runtime", "render-aware-dtd", "playback-detector-fault", exception));
    }
}
