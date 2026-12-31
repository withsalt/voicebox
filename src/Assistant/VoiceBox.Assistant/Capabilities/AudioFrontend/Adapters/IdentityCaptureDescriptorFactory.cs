using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

/// <summary>从全双工音频服务探测设备元数据并构建 <see cref="IdentityCaptureDescriptor"/>（将硬件查询隔离在 AudioFrontend 适配器层）。</summary>
internal static class IdentityCaptureDescriptorFactory
{
    public static IdentityCaptureDescriptor FromDuplexService(IAudioDuplexService duplex, IAcousticProcessingMetricsSource? acousticDiagnostics)
    {
        ArgumentNullException.ThrowIfNull(duplex);
        ArgumentNullException.ThrowIfNull(duplex.Options);

        int sampleRate = duplex.Options.SampleRate is > 0 and <= int.MaxValue ? (int)duplex.Options.SampleRate : 1;
        int channels = duplex.Options.ChannelCount is > 0 and <= int.MaxValue ? (int)duplex.Options.ChannelCount : 1;
        string? deviceId = TryResolveCaptureDeviceId(duplex);

        return IdentityCaptureDescriptor.Create(
            sampleRate,
            channels,
            duplex.Options.SampleFormat,
            duplex.EnableHpf,
            duplex.EnableAec,
            acousticDiagnostics?.GetType().Name,
            captureProcessorDigest: null,
            modelDigest: null,
            captureDeviceId: deviceId);
    }

    private static string? TryResolveCaptureDeviceId(IAudioDuplexService audio)
    {
        try
        {
            IReadOnlyList<AudioDevice> devices = audio.ListAudioDevices(AudioDeviceType.Input, includeAllBackends: false);
            if (devices is null || devices.Count == 0)
                return null;

            int defaultId = audio.GetDefaultInputDevice();
            AudioDevice? matched = null;
            for (int i = 0; i < devices.Count; i++)
            {
                AudioDevice candidate = devices[i];
                if (candidate.MaxInputChannels <= 0 || string.IsNullOrWhiteSpace(candidate.Name))
                    continue;
                if (candidate.Id == defaultId)
                {
                    matched = candidate;
                    break;
                }
                if (matched is null && candidate.IsDefault)
                    matched = candidate;
            }

            return matched is not null ? $"{matched.HostApi}:{matched.Name.Trim()}" : null;
        }
        catch
        {
            return null;
        }
    }
}
