using Microsoft.Extensions.Logging;
using System.Text;
using System.Threading.Channels;
using VoiceBox.Assistant.Capabilities.Playback.Buffering;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Audio.Common.Resampling.Service;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Controllers;

/// <summary>
/// 端到端串联「文本流 → 清洗 → 分句 → TTS 流 →（同格式零拷贝直通 / 异格式重采样）→ 预缓冲 → 设备播放队列 → 排空」。
/// </summary>
internal sealed class TtsPlaybackPump
{
    private readonly PlaybackConfig _config;
    private readonly IStreamingTtsService _tts;
    private readonly TtsSynthesisOptions? _ttsOptions;
    private readonly BoundedPlaybackWriter _playbackWriter;
    private readonly PlaybackDrainWaiter _drainWaiter;
    private readonly IAudioResampleService _resampler;
    private readonly long? _ownerTurnId;
    private readonly IPlaybackObserver? _observer;
    private float[] _scratch;

    public TtsPlaybackPump(
        PlaybackConfig config,
        IStreamingTtsService tts,
        TtsSynthesisOptions? ttsOptions,
        IAssistantAudioOutput playback,
        IAudioResampleService resampler,
        TimeProvider timeProvider,
        ILogger logger,
        long? ownerTurnId = null,
        IPlaybackObserver? observer = null,
        float[]? scratchBuffer = null,
        SpeechPlaybackRequest? request = null)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _tts = tts ?? throw new ArgumentNullException(nameof(tts));
        _ttsOptions = ttsOptions;
        _resampler = resampler ?? throw new ArgumentNullException(nameof(resampler));
        _ownerTurnId = ownerTurnId;
        _observer = observer;
        _playbackWriter = new BoundedPlaybackWriter(playback, logger, timeProvider, ownerTurnId, observer, request, config.StartupGuardMs);
        _drainWaiter = new PlaybackDrainWaiter(playback, logger, config.TailBufferMs, timeProvider);
        _scratch = scratchBuffer is { Length: > 0 } ? scratchBuffer : new float[4096];
    }

    internal float[] ScratchBuffer => _scratch;

    public async Task<string> RunAsync(IAsyncEnumerable<SpeakableTextDelta> textStream, CancellationToken ct)
    {
        using var pipelineCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct);
        CancellationToken pipelineToken = pipelineCancellation.Token;
        var sentences = new SpeakableSentenceQueue(_config.MinSentenceChars, _config.MaxSentenceChars);
        var visible = new StringBuilder();
        int ttsOutputSampleRate = _tts.OutputSampleRate;
        int ttsOutputChannels = Math.Max(1, _tts.OutputChannels);
        int playbackSampleRate = _config.TargetFormat.SampleRate;
        int playbackChannels = _config.TargetFormat.Channels;

        using var preroll = new PrerollGate(ComputePrerollThresholdSamples(playbackSampleRate, playbackChannels), _playbackWriter);
        Task<long> synthesisTask = RunSynthesisAsync();

        async Task<long> RunSynthesisAsync()
        {
            try
            {
                return await SynthesizeQueuedSentencesAsync(
                    sentences.Reader,
                    preroll,
                    playbackSampleRate,
                    playbackChannels,
                    ttsOutputSampleRate,
                    ttsOutputChannels,
                    pipelineToken).ConfigureAwait(false);
            }
            catch
            {
                await CancelPipelineAsync().ConfigureAwait(false);
                throw;
            }
        }

        async Task CancelPipelineAsync()
        {
            try { await pipelineCancellation.CancelAsync().ConfigureAwait(false); }
            catch { }
        }

        try
        {
            await foreach (SpeakableTextDelta delta in textStream.WithCancellation(pipelineToken).ConfigureAwait(false))
            {
                if (!string.IsNullOrEmpty(delta.Text))
                {
                    visible.Append(delta.Text);
                    await sentences.WriteAsync(delta.Text, pipelineToken).ConfigureAwait(false);
                }

                if (delta.ForceSpeechBoundary)
                {
                    TaskCompletionSource completion =
                        delta.SpeechBoundaryCompletion ?? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    await sentences.FlushAsync(completion, pipelineToken).ConfigureAwait(false);
                    await AwaitSpeechBoundaryAsync(completion.Task, synthesisTask, pipelineToken).ConfigureAwait(false);
                }
            }

            await sentences.CompleteAsync(pipelineToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            sentences.Fail(ex);
            await CancelPipelineAsync().ConfigureAwait(false);
            try { await synthesisTask.ConfigureAwait(false); }
            catch when (ex is not OperationCanceledException || ct.IsCancellationRequested) { }
            throw;
        }

        long enqueuedSamples = await synthesisTask.ConfigureAwait(false);
        await _drainWaiter.WaitAsync(enqueuedSamples, playbackSampleRate, ct).ConfigureAwait(false);
        return visible.ToString();
    }

    private int ComputePrerollThresholdSamples(int sampleRate, int channels)
    {
        if (_config.PreRollMs <= 0 || sampleRate <= 0 || channels <= 0)
            return 0;
        long samples = (long)_config.PreRollMs * sampleRate * channels / 1000;
        return samples > int.MaxValue ? int.MaxValue : (int)samples;
    }

    private async Task<long> SynthesizeQueuedSentencesAsync(
        ChannelReader<SentenceItem> sentences,
        PrerollGate preroll,
        int playbackSampleRate,
        int playbackChannels,
        int sourceSampleRateFallback,
        int sourceChannelsFallback,
        CancellationToken ct)
    {
        long enqueuedSamples = 0;
        long lastBoundarySamples = 0;
        await foreach (SentenceItem item in sentences.ReadAllAsync(ct).ConfigureAwait(false))
        {
            try
            {
                if (item.Text is not null)
                {
                    enqueuedSamples += await SynthesizeAndEnqueueAsync(
                        item.Text,
                        preroll,
                        playbackSampleRate,
                        playbackChannels,
                        sourceSampleRateFallback,
                        sourceChannelsFallback,
                        ct).ConfigureAwait(false);
                }

                if (item.Completion is not null && enqueuedSamples > lastBoundarySamples)
                {
                    await preroll.FlushAsync(ct).ConfigureAwait(false);
                    lastBoundarySamples = enqueuedSamples;
                }

                item.Completion?.TrySetResult();
            }
            catch (Exception exception)
            {
                item.Completion?.TrySetException(exception);
                throw;
            }
        }

        await preroll.FlushAsync(ct).ConfigureAwait(false);
        return enqueuedSamples;
    }

    private async Task<int> SynthesizeAndEnqueueAsync(
        string sentence,
        PrerollGate preroll,
        int playbackSampleRate,
        int playbackChannels,
        int sourceSampleRateFallback,
        int sourceChannelsFallback,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(sentence))
            return 0;

        int sampleCount = 0;
        bool speechScheduled = false;
        bool usedResampler = false;

        await foreach (TtsAudioChunk ttsChunk in _tts.SynthesizeStreamAsync(sentence, _ttsOptions, ct).WithCancellation(ct).ConfigureAwait(false))
        {
            if (ttsChunk.Samples.Length == 0)
                continue;

            int srcRate = ttsChunk.SampleRate > 0 ? ttsChunk.SampleRate : sourceSampleRateFallback;
            int srcChannels = ttsChunk.Channels > 0 ? ttsChunk.Channels : sourceChannelsFallback;
            if (!speechScheduled)
            {
                speechScheduled = true;
                NotifySpeechScheduled(sentence);
            }

            if (srcRate == playbackSampleRate && srcChannels == playbackChannels)
            {
                if (usedResampler)
                {
                    sampleCount += await FlushResamplerAsync(preroll, playbackChannels, ct).ConfigureAwait(false);
                    usedResampler = false;
                }

                // 同格式绕过重采样，ReadOnlyMemory<float> 零拷贝直通 PrerollGate 与设备写入口。
                await preroll.EnqueueAsync(ttsChunk.Samples, ct).ConfigureAwait(false);
                sampleCount += ttsChunk.Samples.Length / playbackChannels;
                continue;
            }

            if (!usedResampler)
            {
                _resampler.Reset();
                usedResampler = true;
            }

            int produced = _resampler.Convert(ttsChunk.Samples, srcRate, srcChannels, ref _scratch);
            if (produced == 0)
                continue;

            await preroll.EnqueueAsync(_scratch.AsMemory(0, produced), ct).ConfigureAwait(false);
            sampleCount += produced / playbackChannels;
        }

        if (usedResampler)
            sampleCount += await FlushResamplerAsync(preroll, playbackChannels, ct).ConfigureAwait(false);

        return sampleCount;
    }

    private async Task<int> FlushResamplerAsync(PrerollGate preroll, int playbackChannels, CancellationToken ct)
    {
        int flushed = _resampler.Flush(ref _scratch);
        if (flushed <= 0)
            return 0;

        await preroll.EnqueueAsync(_scratch.AsMemory(0, flushed), ct).ConfigureAwait(false);
        return flushed / playbackChannels;
    }

    private static async Task AwaitSpeechBoundaryAsync(Task boundary, Task synthesisTask, CancellationToken cancellationToken)
    {
        Task completed = await Task.WhenAny(boundary, synthesisTask).ConfigureAwait(false);
        if (ReferenceEquals(completed, synthesisTask))
            await synthesisTask.ConfigureAwait(false);
        await boundary.WaitAsync(cancellationToken).ConfigureAwait(false);
    }

    private void NotifySpeechScheduled(string text)
    {
        if (_ownerTurnId is { } turnId)
            _observer?.OnSentenceScheduled(turnId, text);
    }
}
