using Microsoft.Extensions.Logging;
using VoiceAssistantDemo.Configuration;
using VoiceAssistantDemo.ConsoleUI;
using VoiceAssistantDemo.Diagnostics;
using VoiceAssistantDemo.Logging;
using VoiceAssistantDemo.Presentation;
using VoiceAssistantDemo.Tools;
using VoiceBox.Assistant;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Conversation;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.SpeakerEnrollment;
using VoiceBox.Apm.WebRtc;

namespace VoiceAssistantDemo
{
    /// <summary>组装语音服务、日志和控制台交互，管理 Demo 生命周期。</summary>
    internal static class Program
    {
        static async Task Main()
        {
            if (OperatingSystem.IsWindows())
            {
                try { Console.OutputEncoding = System.Text.Encoding.UTF8; } catch { }
                try { Console.InputEncoding = System.Text.Encoding.UTF8; } catch { }
            }

            // 后创建的资源先释放，日志工厂关闭后再收尾控制台缓存。
            using var display = new ConsoleDisplay(Console.Out, interactive: !Console.IsOutputRedirected);
            var input = new ConsoleInput(Console.In, interactive: !Console.IsInputRedirected);
            using var loggerFactory = DemoLogging.CreateLoggerFactory(DemoLoggingConfiguration.FromEnvironment(), display.WriteLog);

            display.WriteLines(string.Empty, "  正在唤醒语音助手, 首次启动需要加载模型, 请稍候...", string.Empty);

            //using var services = Plan01_CPU_8GRAM_ALL_LOCAL.Build(loggerFactory);
            using var services = Plan04_MIX_8GVRAM_ASR_GPU_TTS_CPU_LLM_ONLINE.Build(loggerFactory);

            //tts
            var tts = services.Tts;
            var ttsVoiceName = tts.GetDefaultVoice()?.Name;
            var availableVoices = tts.ListVoices();
            display.WriteLines(
                $"  [TTS] 已加载, 输出 {tts.OutputSampleRate}Hz/{tts.OutputChannels}ch, 使用音色: {ttsVoiceName}",
                $"  [TTS] 可选音色: {string.Join(", ", availableVoices.Select(v => v.Name))}");

            // 注册并启用唤醒、播放期打断与单讲的在线多用户声纹确认（全链路 AS-Norm Z-score）。
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                RegistryDirectory = Path.Combine("tmp", "speakers"),
                MinSpeechDuration = TimeSpan.FromMilliseconds(500),
            };
            {
                using var calibrationStimulus = new TtsCalibrationStimulusPlayer(services.Audio, tts, ttsVoiceName, AudioDefaults.TtsSpeed);

                // 注册使用与在线验证相同的 identity tap 和前端指纹，包含受控双讲校准与跨用户碰撞检测。
                var enrollment = new SpeakerEnrollmentCoordinator(
                    services.Audio,
                    services.Vad,
                    services.Speaker,
                    speakerOptions,
                    new SpeakerEnrollmentOptions(),
                    calibrationStimulus,
                    services.AcousticDiagnostics,
                    loggerFactory.CreateLogger<SpeakerEnrollmentCoordinator>());
                var enrollmentInteraction = new SpeakerEnrollmentConsoleInteraction(display, input, AudioDefaults.WakeupWord);
                await enrollmentInteraction.EnsureRegisteredAsync(enrollment, calibrationStimulus);
            }

            // 保存真正送入 ASR 的 pre-roll + 后续音频，便于回听双讲短句误识别。
            // 每个会话最多保留 60 秒；VOICEBOX_ASR_AUDIO_DIR=off 可关闭。
            string? asrAudioDirectory = Environment.GetEnvironmentVariable("VOICEBOX_ASR_AUDIO_DIR");
            using var asrRecording = string.Equals(asrAudioDirectory, "off", StringComparison.OrdinalIgnoreCase)
                ? null
                : new RecognitionAudioRecordingService(
                    services.Asr,
                    string.IsNullOrWhiteSpace(asrAudioDirectory) ? Path.Combine("tmp", "asr-audio") : asrAudioDirectory,
                    AudioDefaults.SampleRate,
                    AudioDefaults.ChannelCount,
                    loggerFactory.CreateLogger<RecognitionAudioRecordingService>());

            // 多用户隔离会话工厂：每个已认证用户槽按需创建独立会话、自动注入安全的用户身份提示卡，
            // 并通过按 userId 隔离的本地快照存储持久化各自历史；无状态工具以 borrowed(owned:false) 共享。
            var dateTimeTool = new CurrentDateTimeTool();
            var weatherTool = new CurrentWeatherTool();
            var snapshotStore = new FileConversationSnapshotStore(Path.Combine("tmp", "conversations"));
            IConversationSessionFactory conversationFactory = new UserConversationSessionFactory(
                services.Llm,
                (_, conv) =>
                {
                    conv.UseOptions(o =>
                    {
                        o.SystemPrompt = AudioDefaults.DefaultAssistantPrompt;
                        o.MaxHistoryTurns = 20;
                        o.EnableThinking = AudioDefaults.IsEnableThinking;
                    });
                    conv.UseTools(tools =>
                    {
                        tools.AddTool(dateTimeTool, owned: false);
                        tools.AddTool(weatherTool, owned: false);
                    });
                },
                snapshotStore,
                loggerFactory);

            VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
                .UseLoggerFactory(loggerFactory)
                .UseOptions(o =>
                {
                    o.TtsVoice = ttsVoiceName;
                    o.TtsSpeed = AudioDefaults.TtsSpeed;
                    o.Wakeup.EnableContinuousConversation = AudioDefaults.IsContinuousConversationEnabled;
                    o.Wakeup.IdleTimeout = TimeSpan.FromMinutes(1);
                    o.ListeningMinDuration = TimeSpan.FromMilliseconds(200);
                    o.ListeningMinRms = 0.02f;
                    o.BargeIn.EnableSpeculativeDucking = true;
                    o.Speaker.RegistryDirectory = speakerOptions.RegistryDirectory;
                    o.Speaker.MinSpeechDuration = speakerOptions.MinSpeechDuration;
                    // Qwen3-TTS 输出 24kHz, 在此降采样到 16kHz 播放; 其流式块调度 [2,4,8,16,16,16]
                    // 后段是大块, 生成耗时可能超过仅 250ms (默认) 的预缓冲领先量, 导致播放队列被抽干、
                    // 回调插静音 → 听感上的"破音/咔哒"。实测 250/400ms 会欠载, 500ms 起稳定 (留约 200ms
                    // 余量), 与独立 Qwen3TtsDemo 使用的 0.5s 预缓冲一致。播放仍有并发 ASR/LLM/barge-in
                    // 抢 GPU, 故取 300ms 留足余量; 若仍偶发可再调大到 500。
                    o.PlaybackPreRoll = TimeSpan.FromMilliseconds(300);
                })
                .UseAudio(services.Audio)
                .UseVad(services.Vad)
                .UseAsr(asrRecording ?? services.Asr)
                .UseTts(services.Tts)
                .UseConversation(conversationFactory)
                .AddWakeup(services.Wakeup)
                .AddSpeakerVerification(services.Speaker)
                .AddBargeIn(new WebRtcAec3DelayEstimatorFactory())
                .AddAcousticMetrics(services.AcousticDiagnostics);
            using var assistant = builder.Build();

            using var presenter = new AssistantConsolePresenter(assistant, display, AudioDefaults.WakeupWord);
            try
            {
                await assistant.StartAsync();
                presenter.ShowReady();
                while (true)
                {
                    ConsoleKey key = await input.ReadKeyAsync();
                    if (key is ConsoleKey.Q or ConsoleKey.Escape)
                        break;
                }
            }
            finally
            {
                display.CompleteResponse(string.Empty);
                display.WriteLines(string.Empty, "  正在结束本次对话...");
                await assistant.StopAsync();
            }
            display.WriteLines(string.Empty, "  下次再聊, 再见。", string.Empty);
        }
    }
}
