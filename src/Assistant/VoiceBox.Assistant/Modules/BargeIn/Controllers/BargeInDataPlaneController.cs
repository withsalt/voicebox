using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Owns the barge-in data plane's reset and fault convergence.
/// </summary>
internal sealed class BargeInDataPlaneController
{
    private readonly IPlaybackBargeInDetector? _detector;
    private readonly ControlMailbox _mailbox;
    private readonly IRuntimeLivenessView _liveness;
    private Exception? _fatalFault;
    private int _faultEventPublished;

    public BargeInDataPlaneController(IPlaybackBargeInDetector? detector, ControlMailbox mailbox, IRuntimeLivenessView liveness)
    {
        _detector = detector;
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _liveness = liveness ?? throw new ArgumentNullException(nameof(liveness));
    }

    public bool TryClaim(out Exception? fatalException)
    {
        fatalException = Volatile.Read(ref _fatalFault);
        return Interlocked.Exchange(ref _faultEventPublished, 1) == 0;
    }

    public Exception? FatalFault => Volatile.Read(ref _fatalFault);

    public void ResetAll() => ResetDecisionState();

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

        _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-006", "runtime", "render-aware-dtd", "playback-detector-fault"));
    }
}
