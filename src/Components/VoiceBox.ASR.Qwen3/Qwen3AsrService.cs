using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.ASR.Qwen3.Internal;
using VoiceBox.ASR.Qwen3.Pump;
using VoiceBox.ASR.Qwen3.Session;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.ASR.Qwen3
{
    /// <summary>
    /// Production-grade streaming ASR service for Qwen3-ASR ONNX exports.
    /// </summary>
    /// <remarks>
    /// Architecture
    /// ------------
    /// The service is composed of three collaborating layers:
    ///
    ///   * <see cref="Qwen3AsrRuntime"/> — owns the heavy ONNX sessions (encoder
    ///     + autoregressive decoder + KV cache), tokenizer and Whisper feature
    ///     extractor. One instance per service; stateless across calls.
    ///   * <see cref="Qwen3AsrSession"/> — per-stream state, ingress audio channel,
    ///     and result channel. The shared service manager retains sessions until release.
    ///   * <see cref="Qwen3AsrAudioPump"/> — background loop draining audio,
    ///     accumulating the waveform and triggering rolling re-transcription.
    ///
    /// Streaming semantics
    /// -------------------
    /// Qwen3-ASR is an offline encoder/decoder model: there is no chunkwise
    /// causal decoding. To still expose <see cref="IStreamingAsrService"/> we adopt
    /// the same windowed re-transcription pattern as the upstream Python
    /// reference: every <c>ChunkDuration</c> of accumulated audio we re-encode
    /// from the start and re-decode, optionally seeding the prompt with the
    /// previously decoded text (minus its last few tokens) so the model keeps
    /// continuity without drifting near the bleeding edge.
    ///
    /// Concurrency
    /// -----------
    /// ONNX inference is heavy (especially on CPU), and the runtime owns mutable
    /// encoder/decoder scratch state. A service instance therefore accepts only
    /// one concurrent inference.
    /// </remarks>
    public sealed class Qwen3AsrService : AsrServiceBase, IStreamingAsrService
    {
        private readonly Qwen3AsrOptions _options;
        private readonly ILogger<Qwen3AsrService> _logger;
        private readonly IQwen3AsrRuntime _runtime;
        private readonly SemaphoreSlim _recognitionGate;

        public Qwen3AsrService(IOptions<Qwen3AsrOptions> options, ILogger<Qwen3AsrService>? logger = null)
            : base(options?.Value?.MaxConcurrentSessions ?? 8)
        {
            ArgumentNullException.ThrowIfNull(options);
            _options = options.Value ?? throw new ArgumentNullException(nameof(options));
            _logger = logger ?? NullLogger<Qwen3AsrService>.Instance;

            ValidateOptions(_options);
            _runtime = new Qwen3AsrRuntime(_options, _logger);
            _recognitionGate = new SemaphoreSlim(_options.MaxConcurrentInferences, _options.MaxConcurrentInferences);
            _runtime.Warmup();
        }

        internal Qwen3AsrService(Qwen3AsrOptions options, IQwen3AsrRuntime runtime, ILogger<Qwen3AsrService>? logger = null)
            : base(options?.MaxConcurrentSessions ?? 8)
        {
            _options = options ?? throw new ArgumentNullException(nameof(options));
            _logger = logger ?? NullLogger<Qwen3AsrService>.Instance;

            ValidateOptions(_options);
            _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
            _recognitionGate = new SemaphoreSlim(_options.MaxConcurrentInferences, _options.MaxConcurrentInferences);
            _runtime.Warmup();
        }

        protected override AsrSession CreateSession(string sessionId)
        {
            return new Qwen3AsrSession(sessionId, _options.DefaultContext,
                NormalizeLanguage(_options.ForceLanguage),
                Math.Max(1, (int)Math.Round(_options.ChunkDuration.TotalSeconds * 16000)),
                _options.UnfixedChunkCount, _options.UnfixedTokenCount,
                _options.MaxNewTokens, _options.MaxBufferChunks, _runtime,
                _recognitionGate, _options.FinishDrainTimeout, _logger);
        }

        protected override void DisposeProvider()
        {
            try { _runtime.Dispose(); }
            finally { _recognitionGate.Dispose(); }
        }

        public async IAsyncEnumerable<AsrResult> StreamResultsAsync(
            string sessionId,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
            EnsureServiceActive();

            if (!TryGetSession<Qwen3AsrSession>(sessionId, out var session))
                throw new InvalidOperationException($"Session not found: {sessionId}");

            await foreach (var item in session.ResultReader.ReadAllAsync(ct).ConfigureAwait(false))
                yield return item;
        }

        private static void ValidateOptions(Qwen3AsrOptions options)
        {
            if (string.IsNullOrWhiteSpace(options.ModelPath))
                throw new ArgumentException("Qwen3AsrOptions.ModelPath must be set.");
            if (options.MaxNewTokens <= 0)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be ≥ 1.");
            if (options.MaxBufferChunks < 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxBufferChunks must be ≥ 1.");
            if (options.MaxConcurrentSessions < 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxConcurrentSessions must be ≥ 1.");
            if (options.MaxConcurrentInferences != 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxConcurrentInferences must be exactly 1 because a runtime instance cannot execute concurrent inference safely.");
            if (options.ChunkDuration <= TimeSpan.Zero)
                throw new ArgumentOutOfRangeException(nameof(options), "ChunkDuration must be > 0.");
            if (options.UnfixedChunkCount < 0)
                throw new ArgumentOutOfRangeException(nameof(options), "UnfixedChunkCount must be ≥ 0.");
            if (options.UnfixedTokenCount < 0)
                throw new ArgumentOutOfRangeException(nameof(options), "UnfixedTokenCount must be ≥ 0.");
            if (options.FinishDrainTimeout < TimeSpan.Zero)
                throw new ArgumentOutOfRangeException(nameof(options), "FinishDrainTimeout must be >= 0.");
        }

        private static string? NormalizeLanguage(string? language)
        {
            if (string.IsNullOrWhiteSpace(language)) return null;
            string s = language.Trim();
            return char.ToUpperInvariant(s[0]) + s.Substring(1).ToLowerInvariant();
        }

    }
}
