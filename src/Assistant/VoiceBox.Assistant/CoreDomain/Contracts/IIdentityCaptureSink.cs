using VoiceBox.Assistant.CoreDomain.Audio;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>
/// 身份识别采集抽头消费契约。在双工音频回调线程同步调用，实现方仅做快速拷贝入环。
/// </summary>
internal interface IIdentityCaptureSink
{
    void OnIdentityCapture(in IdentityCaptureFrame frame);
}
