using System.Buffers;
using Microsoft.Extensions.Logging;
using VoiceBox.ASR.Qwen3;
using VoiceBox.Audio.PortAudio;
using VoiceBox.Core;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.DNR.RNNoise;
using VoiceBox.VAD.FireRed;

namespace Qwen3ASRDemo
{
    internal class Program
    {
        private static string? _currentSessionId;
        private static long _utteranceToken;
        private static long _activeUtteranceToken;
        private static List<AudioSegment>? _pendingSegments;
        private static readonly object _sessionLock = new();
        private static readonly AudioTrack _audioTrack = new(16000 * 60);
        private static long _captureSampleOffset;

        private const string BASE_MODEL_DIR = @"D:\ML\Audio\voicebox_models\v1";
        private static readonly string ModelPath = Path.Combine(BASE_MODEL_DIR, "asr", "qwen3", "qwen3-asr-0.6B-onnx-fp16");
        private static readonly OnnxExecutionProvider onnxProvider = OnnxExecutionProvider.Cpu;

        static async Task Main(string[] args)
        {
            using var audioServiceProxy = new AudioServiceManager()
                .AddLogger(b =>
                {
                    b.SetMinimumLevel(LogLevel.Information);
                    b.AddSimpleConsole(o =>
                    {
                        o.SingleLine = true;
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
                    options.ExecutionProvider = onnxProvider;
                })
                .AddRNNoiseDNRService(options =>
                {
                    options.SampleRate = 16000;
                    options.ChannelCount = 1;
                    options.SampleFormat = SampleFormat.Float32;
                })
                .AddQwen3ASRService(options =>
                {
                    options.ModelPath = ModelPath;
                    options.ExecutionProvider = onnxProvider;
                    options.ChunkSizeSec = 3.0;
                })
                .Build();

            using var recordService = audioServiceProxy.GetAudioRecordInstance();
            using var vadService = audioServiceProxy.GetVoiceActivityDetectInstance();
            using var dnrService = audioServiceProxy.GetDNRServiceInstance();
            using var asrService = audioServiceProxy.GetStreamASRServiceInstance();

            var inputDevices = recordService.ListAudioDevices(AudioDeviceType.Input)?.OrderBy(s => s.Id).ToList();
            Console.WriteLine("可用输入设备:");
            foreach (var item in inputDevices ?? new())
            {
                Console.WriteLine($"{item.Id}. {item.Name}{(item.IsDefault ? "【默认设备】" : "")}");
            }
            Console.WriteLine();

            vadService.OnSpeechStarted += async (object? sender, VadSpeechEventArgs e) =>
            {
                Console.WriteLine("检测到说话开始...");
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

                    Console.WriteLine($"ASR会话已启动: {startedSessionId}");

                    string activeSessionId = startedSessionId;
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            await foreach (var result in asrService.GetStreamResultAsync(activeSessionId, default))
                            {
                                if (!string.IsNullOrWhiteSpace(result.Text))
                                    Console.WriteLine($"[实时][{activeSessionId}] {result.Text}");
                            }
                        }
                        catch (Exception ex)
                        {
                            Console.Error.WriteLine($"[ASR错误][{activeSessionId}] {ex.Message}");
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
                    Console.Error.WriteLine($"启动ASR会话失败: {ex.Message}");
                }
            };

            vadService.OnSpeaking += (object? sender, VadSpeechEventArgs e) =>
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
                                Console.Error.WriteLine($"发送ASR音频失败 ({sessionId}): {error}");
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
                    Console.Error.WriteLine($"处理OnSpeaking失败: {ex.Message}");
                }

                if (failedSessionId is not null)
                    _ = SafeCancelSessionAsync(asrService, failedSessionId);
            };

            vadService.OnSpeechEnded += async (object? sender, VadSpeechEventArgs e) =>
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

                if (sessionId != null)
                {
                    try
                    {
                        var result = await asrService.FinishSessionAsync(sessionId);
                        Console.WriteLine($"\n=== 本轮识别结果 ===");
                        Console.WriteLine($"文本: {result?.Text ?? "(空)"}");
                        Console.WriteLine($"====================\n");
                    }
                    catch (Exception ex)
                    {
                        Console.Error.WriteLine($"结束ASR会话失败: {ex.Message}");
                    }
                }
            };

            recordService.OnDataAvailable += (e) =>
            {
                try
                {
                    Span<float> denoiseBuffer = e.Length <= 4096 ? stackalloc float[e.Length] : new float[e.Length];
                    e.CopyTo(denoiseBuffer);

                    int produced = dnrService.Process(denoiseBuffer);
                    if (produced > 0)
                    {
                        ReadOnlySpan<float> processed = denoiseBuffer[..produced];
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

            await recordService.StartRecordingAsync();
            Console.WriteLine("开始录音... 按Q键停止录音。");

            while (true)
            {
                var key = Console.ReadKey(true);
                if (key.Key == ConsoleKey.Escape || key.Key == ConsoleKey.Q)
                {
                    Console.WriteLine("正在停止录音...");
                    await recordService.StopRecordingAsync();
                    break;
                }
            }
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
                Console.Error.WriteLine($"取消ASR会话失败 ({sessionId}): {ex.Message}");
            }
        }
    }
}
