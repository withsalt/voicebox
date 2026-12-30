using System;
using System.Collections.Generic;
using System.Text;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AecService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.DnrService;
using VoiceBox.Core.Services.LlmService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.HpfService;

namespace VoiceBox.Core
{
    public interface IAudioServiceManager : IDisposable
    {
        /// <summary>
        /// 录音
        /// </summary>
        /// <returns></returns>
        IAudioRecordService GetAudioRecordService(string? name = null);

        /// <summary>
        /// 音频播放
        /// </summary>
        /// <returns></returns>
        IAudioPlayService GetAudioPlayService(string? name = null);

        /// <summary>
        /// 全双工录放音频
        /// </summary>
        /// <returns></returns>
        IAudioDuplexService GetAudioDuplexService(string? name = null);

        /// <summary>
        /// VAD
        /// </summary>
        /// <returns></returns>
        IVoiceActivityDetectionService GetVadService(string? name = null);

        /// <summary>
        /// 实时降噪
        /// </summary>
        /// <returns></returns>
        IDigitalNoiseReductionService GetDnrService(string? name = null);

        /// <summary>
        /// 声学回声消除
        /// </summary>
        /// <returns></returns>
        IAcousticEchoCancellationService GetAecService(string? name = null);

        /// <summary>
        /// 获取可选的声学处理指标源。
        /// </summary>
        IAcousticProcessingMetricsSource GetAcousticMetricsSource(string? name = null);

        /// <summary>
        /// 高通滤波
        /// </summary>
        /// <returns></returns>
        IHighPassFilterService GetHpfService(string? name = null);

        /// <summary>
        /// 流式（实时）语音识别
        /// </summary>
        /// <returns></returns>
        IStreamingAsrService GetStreamingAsrService(string? name = null);

        /// <summary>
        /// 非实时语音识别
        /// </summary>
        /// <returns></returns>
        IAsrService GetAsrService(string? name = null);

        /// <summary>
        /// 语音唤醒
        /// </summary>
        /// <returns></returns>
        IWakeupService GetWakeupService(string? name = null);

        /// <summary>
        /// 说话人验证 (声纹)
        /// </summary>
        /// <returns></returns>
        ISpeakerService GetSpeakerService(string? name = null);

        /// <summary>
        /// 语音合成 (TTS)
        /// </summary>
        /// <returns></returns>
        ITtsService GetTtsService(string? name = null);

        /// <summary>
        /// 流式语音合成 (TTS)
        /// </summary>
        /// <returns></returns>
        IStreamingTtsService GetStreamingTtsService(string? name = null);

        /// <summary>
        /// 大语言模型推理 (LLM)
        /// </summary>
        /// <returns></returns>
        ILlmService GetLlmService(string? name = null);

        /// <summary>
        /// 流式大语言模型推理 (LLM)
        /// </summary>
        /// <returns></returns>
        IStreamingLlmService GetStreamingLlmService(string? name = null);
    }
}
