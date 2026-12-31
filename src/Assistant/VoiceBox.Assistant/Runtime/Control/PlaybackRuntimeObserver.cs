using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 播放引擎薄适配器：在首次硬件写入前唯一合法启动 <see cref="PlaybackStartupGuard"/>（修复 BUG-19），
/// 同步更新回声文本防护、转发传输启动信号并在 TTS 音色切换时重置声纹回声竞争库。
/// </summary>
internal sealed class PlaybackRuntimeObserver(
    ControlChannel control,
    PlaybackStartupGuard startupGuard,
    PlaybackTextEchoGuard echoGuard,
    ISpeakerVerifier? speaker = null) : IPlaybackObserver
{
    private readonly ControlChannel _control = control ?? throw new ArgumentNullException(nameof(control));
    private readonly PlaybackStartupGuard _startupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
    private readonly PlaybackTextEchoGuard _echoGuard = echoGuard ?? throw new ArgumentNullException(nameof(echoGuard));
    private readonly ISpeakerVerifier? _speaker = speaker;

    public void OnBeforeFirstHardwareWrite(long ownerTurnId, int startupGuardMs)
    {
        if (startupGuardMs > 0)
            _startupGuard.Start(startupGuardMs);
    }

    public void OnFirstHardwareWriteCommitted(long ownerTurnId)
    {
        if (ownerTurnId > 0)
            _ = _control.TryEnqueueCritical(ControlMessage.PlaybackTransportStarted(ownerTurnId));
    }

    public void OnFirstHardwareWriteAborted(long ownerTurnId) => _startupGuard.Clear();

    public void OnSentenceScheduled(long ownerTurnId, string sentence)
    {
        if (!string.IsNullOrEmpty(sentence))
            _echoGuard.AppendScheduledSpeech(ownerTurnId, sentence);
    }

    public void OnPlaybackStopped() { }

    public void OnTtsVoiceChanged(string? voice) => _speaker?.ResetEchoCompetitors();
}
