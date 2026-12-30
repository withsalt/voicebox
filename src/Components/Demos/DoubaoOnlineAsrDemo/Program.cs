using System.Buffers;
using Microsoft.Extensions.Logging;
using VoiceBox.ASR.DoubaoOnline;
using VoiceBox.Audio.PortAudio;
using VoiceBox.Core;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.DNR.RNNoise;
using VoiceBox.VAD.FireRed;

namespace DoubaoOnlineAsrDemo
{
    /// <summary>
    /// 基于火山引擎「豆包流式语音识别模型 2.0」双向流式 WebSocket 接口的实时识别 Demo。
    /// 麦克风采集 → RNNoise 降噪 → FireRed VAD 分句 → 每段语音开一条 ASR 会话，实时上屏 + 收尾出终稿。
    ///
    /// 鉴权 (新版控制台) 通过环境变量提供：
    ///   VOLC_ASR_API_KEY      —— X-Api-Key (新版控制台 API Key)
    ///   VOLC_ASR_RESOURCE_ID  —— 可选，默认 volc.seedasr.sauc.duration (豆包 2.0 小时版)
    /// </summary>
    internal class Program
    {
        private static string? _currentSessionId;
        private static long _utteranceToken;
        private static long _activeUtteranceToken;
        private static readonly object _sessionLock = new();
        private static readonly AudioTrack _audioTrack = new(16000 * 60);
        private static long _captureSampleOffset;

        /// <summary>
        /// 连接建立期间的待喂入坐标队列（零 PCM 拷贝，仅保存 AudioSegment 坐标）。
        /// null  = 无正在建立中的会话（静默期或会话已就绪）。
        /// !null = StartSessionAsync 尚未完成，OnSpeaking 仅记录坐标，握手完成后从 _audioTrack 零拷贝回放。
        /// 全程由 _sessionLock 保护。
        /// </summary>
        private static List<AudioSegment>? _pendingSegments;

        static async Task Main(string[] args)
        {
            var (apiKey, resourceId) = ReadCredentials();
            if (string.IsNullOrWhiteSpace(apiKey))
            {
                Console.WriteLine("未检测到鉴权配置。请设置环境变量后重试：");
                Console.WriteLine("  新版控制台: VOLC_ASR_API_KEY[, VOLC_ASR_RESOURCE_ID]");
                return;
            }

            using var audioServiceProxy = new AudioServiceManager()
                .AddLogger(b =>
                {
                    b.SetMinimumLevel(LogLevel.Information);
                    b.AddSimpleConsole(o =>
                    {
                        o.TimestampFormat = "HH:mm:ss ";
                    });
                })
                .AddPortAudioRecordService(options =>
                {
                    options.SampleRate = 16000;
                    options.ChannelCount = 1;
                    options.SampleFormat = SampleFormat.Float32;
                })
                .AddFireRedVoiceActivityDetectService(options =>
                {
                    options.SampleRate = 16000;
                    options.ChannelCount = 1;
                    options.SampleFormat = SampleFormat.Float32;
                })
                .AddRNNoiseDNRService(options =>
                {
                    options.SampleRate = 16000;
                    options.ChannelCount = 1;
                    options.SampleFormat = SampleFormat.Float32;
                })
                .AddDoubaoOnlineASRService(options =>
                {
                    options.ApiKey = apiKey;
                    if (!string.IsNullOrWhiteSpace(resourceId))
                        options.ResourceId = resourceId!;

                    options.StreamMode = SeedAsrStreamMode.Bidirectional;
                    options.PackageDurationMs = 100;
                    options.ShowUtterances = true;     // 便于区分已确定/未确定文本
                    options.EnablePunc = true;
                    options.EnableItn = true;
                    // 实时麦克风音频天然按实时到达，无需再节流。
                    options.ThrottleSendToRealtime = false;
                })
                .Build();

            using var recordService = audioServiceProxy.GetAudioRecordInstance();
            using var vadService = audioServiceProxy.GetVoiceActivityDetectInstance();
            using var dnrService = audioServiceProxy.GetDNRServiceInstance();
            using var asrService = audioServiceProxy.GetStreamASRServiceInstance();

            PrintInputDevices(recordService);

            WireVadHandlers(vadService, asrService);
            WireRecording(recordService, dnrService, vadService);

            await recordService.StartRecordingAsync();
            Console.WriteLine("开始录音... 说话即可实时识别，按 Q 或 Esc 停止。");

            while (true)
            {
                var key = Console.ReadKey(true);
                if (key.Key is ConsoleKey.Escape or ConsoleKey.Q)
                {
                    Console.WriteLine("正在停止录音...");
                    await recordService.StopRecordingAsync();
                    break;
                }
            }
        }

        private static (string? apiKey, string? resourceId) ReadCredentials()
        {
            string? Get(string k) => Environment.GetEnvironmentVariable(k) is { Length: > 0 } v ? v : null;
            return (Get("VOLC_ASR_API_KEY"), Get("VOLC_ASR_RESOURCE_ID"));
        }

        private static void PrintInputDevices(IAudioRecordService recordService)
        {
            var inputDevices = recordService.ListAudioDevices(AudioDeviceType.Input)?.OrderBy(s => s.Id).ToList();
            Console.WriteLine("可用输入设备:");
            foreach (var item in inputDevices ?? new())
                Console.WriteLine($"{item.Id}. {item.Name}{(item.IsDefault ? "【默认设备】" : "")}");
            Console.WriteLine();
        }

        private static void WireVadHandlers(
            VoiceBox.Core.Services.VadService.IVoiceActivityDetectService vadService,
            IStreamASRService asrService)
        {
            vadService.OnSpeechStarted += async (_, _) =>
            {
                Console.WriteLine("检测到说话开始...");

                // ① 立即分配本轮单调令牌并开启待回放坐标队列 —— OnSpeaking 在握手期间只记坐标不拷贝音频。
                long token;
                lock (_sessionLock)
                {
                    token = ++_utteranceToken;
                    _activeUtteranceToken = token;
                    _currentSessionId = null;
                    _pendingSegments = [];
                }

                string? startedSessionId = null;
                try
                {
                    var session = await asrService.StartSessionAsync();
                    startedSessionId = session.SessionId;

                    // ② 握手完成后：校验本轮是否仍活跃；回放全部缓冲段成功后再原子对外发布 _currentSessionId。
                    bool accepted = false;
                    string? replayError = null;
                    lock (_sessionLock)
                    {
                        if (_activeUtteranceToken == token)
                        {
                            List<AudioSegment>? segments = _pendingSegments;
                            _pendingSegments = null;
                            bool replayOk = true;
                            if (segments is { Count: > 0 })
                            {
                                Console.WriteLine($"回放 {segments.Count} 段连接期间缓冲音频...");
                                foreach (AudioSegment seg in segments)
                                {
                                    if (!TryFeedSegmentToAsr(asrService, startedSessionId, in seg, out replayError))
                                    {
                                        replayOk = false;
                                        break;
                                    }
                                }
                            }

                            if (replayOk)
                            {
                                _currentSessionId = startedSessionId;
                                accepted = true;
                            }
                            else
                            {
                                _activeUtteranceToken = 0;
                            }
                        }
                    }

                    if (!accepted)
                    {
                        if (replayError is not null)
                            Console.Error.WriteLine($"回放缓冲音频失败，取消 ASR 会话 {startedSessionId}: {replayError}");
                        await SafeCancelSessionAsync(asrService, startedSessionId);
                        return;
                    }

                    Console.WriteLine($"ASR 会话已启动: {startedSessionId}");

                    string activeSessionId = startedSessionId;
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            await foreach (var result in asrService.GetStreamResultAsync(activeSessionId))
                            {
                                if (!string.IsNullOrWhiteSpace(result.Text))
                                    Console.WriteLine($"[实时] {result.Text}");
                            }
                        }
                        catch (Exception ex)
                        {
                            Console.Error.WriteLine($"[ASR错误] {ex.Message}");
                        }
                    });
                }
                catch (Exception ex)
                {
                    lock (_sessionLock)
                    {
                        if (_activeUtteranceToken == token)
                        {
                            _activeUtteranceToken = 0;
                            _currentSessionId = null;
                            _pendingSegments = null;
                        }
                    }
                    if (startedSessionId is not null)
                        await SafeCancelSessionAsync(asrService, startedSessionId);
                    Console.Error.WriteLine($"启动 ASR 会话失败: {ex.Message}");
                }
            };

            vadService.OnSpeaking += (_, e) =>
            {
                if (!e.ChunkSegment.IsNonEmpty)
                    return;

                string? failedSessionId = null;
                try
                {
                    lock (_sessionLock)
                    {
                        AudioSegment chunk = e.ChunkSegment;
                        if (_currentSessionId is { } sessionId)
                        {
                            if (!TryFeedSegmentToAsr(asrService, sessionId, in chunk, out string? error))
                            {
                                Console.Error.WriteLine($"发送 ASR 音频失败 ({sessionId}): {error}");
                                _currentSessionId = null;
                                _activeUtteranceToken = 0;
                                failedSessionId = sessionId;
                            }
                        }
                        else if (_pendingSegments is not null)
                        {
                            _pendingSegments.Add(chunk);
                        }
                    }
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"处理 OnSpeaking 失败: {ex.Message}");
                }

                if (failedSessionId is not null)
                    _ = SafeCancelSessionAsync(asrService, failedSessionId);
            };

            vadService.OnSpeechEnded += async (_, e) =>
            {
                Console.WriteLine($"检测到说话结束，时长 {e.Duration.TotalSeconds:F1}s");
                string? sessionId;
                lock (_sessionLock)
                {
                    sessionId = _currentSessionId;
                    _currentSessionId = null;
                    _activeUtteranceToken = 0;
                    _pendingSegments = null;
                }
                if (sessionId is null)
                    return;

                try
                {
                    var result = await asrService.FinishSessionAsync(sessionId);
                    Console.WriteLine("\n=== 本轮识别结果 ===");
                    Console.WriteLine($"文本: {result?.Text ?? "(空)"}");
                    Console.WriteLine("====================\n");
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"结束 ASR 会话失败: {ex.Message}");
                }
            };
        }

        private static bool TryFeedSegmentToAsr(IASRService asrService, string sessionId, in AudioSegment segment, out string? error)
        {
            error = null;
            float[] scratch = ArrayPool<float>.Shared.Rent(4096);
            try
            {
                long cursor = segment.StartSample;
                bool warnedOverrun = false;
                while (cursor < segment.EndSampleExclusive)
                {
                    int chunkLen = (int)Math.Min(4096, segment.EndSampleExclusive - cursor);
                    var sub = new AudioSegment(segment.StreamEpoch, cursor, cursor + chunkLen);
                    if (!_audioTrack.TryReadRange(in sub, 0, scratch.AsSpan(0, chunkLen), out int read, out AudioReadStatus status))
                    {
                        if (status == AudioReadStatus.Overrun)
                        {
                            AudioTrackBounds bounds = _audioTrack.GetBounds();
                            if (bounds.StreamEpoch == segment.StreamEpoch && bounds.RetainedStartSample < segment.EndSampleExclusive)
                            {
                                if (!warnedOverrun)
                                {
                                    Console.Error.WriteLine($"AudioTrack 覆盖部分旧音频，跳过 [{cursor}, {bounds.RetainedStartSample})。");
                                    warnedOverrun = true;
                                }
                                cursor = Math.Max(cursor + 1, bounds.RetainedStartSample);
                                continue;
                            }
                        }
                        error = $"AudioTrack 读取失败: {status}";
                        return false;
                    }

                    asrService.FeedAudio(sessionId, scratch.AsSpan(0, read));
                    cursor += read;
                }

                return true;
            }
            catch (Exception ex)
            {
                error = ex.Message;
                return false;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }

        private static async Task SafeCancelSessionAsync(IASRService asrService, string sessionId)
        {
            try
            {
                await asrService.CancelSessionAsync(sessionId);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"取消 ASR 会话失败 ({sessionId}): {ex.Message}");
            }
        }

        private static void WireRecording(
            IAudioRecordService recordService,
            VoiceBox.Core.Services.DNRService.IDigitalNoiseReductionService dnrService,
            VoiceBox.Core.Services.VadService.IVoiceActivityDetectService vadService)
        {
            recordService.OnDataAvailable += (e) =>
            {
                try
                {
                    Span<float> buffer = e.Length <= 4096 ? stackalloc float[e.Length] : new float[e.Length];
                    e.CopyTo(buffer);
                    int produced = dnrService.Process(buffer);
                    if (produced > 0)
                    {
                        ReadOnlySpan<float> processed = buffer[..produced];
                        var segment = new AudioSegment(1, _captureSampleOffset, _captureSampleOffset + produced);
                        _captureSampleOffset += produced;
                        _audioTrack.Write(processed, in segment);
                        vadService.Predict(processed, in segment);
                    }
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"处理录音失败: {ex.Message}");
                }
            };
        }
    }
}
