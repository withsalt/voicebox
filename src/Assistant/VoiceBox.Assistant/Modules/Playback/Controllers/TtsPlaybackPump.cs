using Microsoft.Extensions.Logging;
using System.Text;
using System.Threading.Channels;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Playback.Buffering;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Audio.Common.Resampling.Service;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.TTSService.Models;

namespace VoiceBox.Assistant.Modules.Playback.Controllers;

/// <summary>
/// 把 (LLM 流 → 文本清洗 → 分句 → TTS 流 → 播放队列) 这一段端到端串起来。
/// 不持有状态机，只负责"消费一条 LLM 流，直到播放结束"。
/// </summary>
internal sealed class TtsPlaybackPump
{
    private readonly IStreamTTSService _tts;
    private readonly TtsSynthesisOptions? _ttsOptions;
    private readonly BoundedPlaybackWriter _playbackWriter;
    private readonly PlaybackDrainWaiter _drainWaiter;
    private readonly int _minSentenceChars;
    private readonly int _prerollMs;
    private readonly IAudioResampleService _resampler;
    private readonly long? _ownerTurnId;
    private readonly Action<long, string>? _onSpeechScheduled;
    private float[] _scratch;

    public TtsPlaybackPump(
        IStreamTTSService tts,
        TtsSynthesisOptions? ttsOptions,
        IAssistantAudioOutput playback,
        ILogger logger,
        int minSentenceChars,
        int tailBufferMs,
        int prerollMs,
        IAudioResampleService resampler,
        long? ownerTurnId,
        Action<long>? onPlaybackStarted,
        Action<long, string>? onSpeechScheduled,
        float[]? scratchBuffer = null,
        SpeechPlaybackRequest? request = null,
        TimeProvider? timeProvider = null)
    {
        _tts = tts ?? throw new ArgumentNullException(nameof(tts));
        _ttsOptions = ttsOptions;
        _playbackWriter = new BoundedPlaybackWriter(playback, logger, ownerTurnId, onPlaybackStarted, request, timeProvider);
        _drainWaiter = new PlaybackDrainWaiter(playback, logger, tailBufferMs, timeProvider);
        _minSentenceChars = minSentenceChars;
        _prerollMs = prerollMs;
        _resampler = resampler ?? throw new ArgumentNullException(nameof(resampler));
        _ownerTurnId = ownerTurnId;
        _onSpeechScheduled = onSpeechScheduled;
        _scratch = scratchBuffer is { Length: > 0 } ? scratchBuffer : new float[4096];
    }

    internal float[] ScratchBuffer => _scratch;

    public async Task<string> RunAsync(IAsyncEnumerable<SpeakableTextDelta> textStream, CancellationToken ct)
    {
        using var pipelineCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct);
        CancellationToken pipelineToken = pipelineCancellation.Token;
        var sentences = new SpeakableSentenceQueue(_minSentenceChars);
        var visible = new StringBuilder();
        int ttsOutputSampleRate = _tts.OutputSampleRate;
        int ttsOutputChannels = Math.Max(1, _tts.OutputChannels);
        int playbackSampleRate = _resampler.TargetSampleRate;
        int playbackChannels = _resampler.TargetChannels;

        using var preroll = new PrerollGate(ComputePrerollThresholdSamples(playbackSampleRate, playbackChannels), _playbackWriter);
        Task<long> synthesisTask = RunSynthesisAsync();

        async Task<long> RunSynthesisAsync()
        {
            try
            {
                return await SynthesizeQueuedSentencesAsync(sentences.Reader, preroll, playbackChannels, ttsOutputSampleRate, ttsOutputChannels, pipelineToken).ConfigureAwait(false);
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
                    if (delta.ForceSpeechBoundary)
                    {
                        TaskCompletionSource completion = delta.SpeechBoundaryCompletion ?? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                        await sentences.FlushAsync(completion, pipelineToken).ConfigureAwait(false);
                        await AwaitSpeechBoundaryAsync(completion.Task, synthesisTask, pipelineToken).ConfigureAwait(false);
                    }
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
        if (_prerollMs <= 0 || sampleRate <= 0 || channels <= 0)
            return 0;
        long samples = (long)_prerollMs * sampleRate * channels / 1000;
        return samples > int.MaxValue ? int.MaxValue : (int)samples;
    }

    private async Task<long> SynthesizeQueuedSentencesAsync(
        ChannelReader<SpeakableSentenceQueue.SentenceItem> sentences,
        PrerollGate preroll,
        int playbackChannels,
        int sourceSampleRateFallback,
        int sourceChannelsFallback,
        CancellationToken ct)
    {
        long enqueuedSamples = 0;
        long lastBoundarySamples = 0;
        await foreach (SpeakableSentenceQueue.SentenceItem item in sentences.ReadAllAsync(ct).ConfigureAwait(false))
        {
            try
            {
                if (item.Text is not null)
                {
                    enqueuedSamples += await SynthesizeAndEnqueueAsync(item.Text, preroll, playbackChannels, sourceSampleRateFallback, sourceChannelsFallback, ct).ConfigureAwait(false);
                }

                if (item.Completion is not null)
                {
                    if (enqueuedSamples <= lastBoundarySamples)
                        throw new InvalidOperationException("A forced speech boundary did not produce any audio samples.");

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
        int playbackChannels,
        int sourceSampleRateFallback,
        int sourceChannelsFallback,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(sentence))
            return 0;

        _resampler.Reset();
        int sampleCount = 0;
        bool speechScheduled = false;

        await foreach (TtsAudioChunk ttsChunk in _tts.GetStreamAudioAsync(sentence, _ttsOptions, ct).WithCancellation(ct).ConfigureAwait(false))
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

            int produced = _resampler.Convert(ttsChunk.Samples, srcRate, srcChannels, ref _scratch);
            if (produced == 0)
                continue;

            await preroll.EnqueueAsync(_scratch, produced, ct).ConfigureAwait(false);
            sampleCount += produced / playbackChannels;
        }

        int flushed = _resampler.Flush(ref _scratch);
        if (flushed > 0)
        {
            if (!speechScheduled)
                NotifySpeechScheduled(sentence);
            await preroll.EnqueueAsync(_scratch, flushed, ct).ConfigureAwait(false);
            sampleCount += flushed / playbackChannels;
        }

        return sampleCount;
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
            _onSpeechScheduled?.Invoke(turnId, text);
    }
}
