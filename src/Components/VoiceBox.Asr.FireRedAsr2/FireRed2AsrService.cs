using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.Asr.FireRedAsr2.Internal;
using VoiceBox.Asr.FireRedAsr2.Internal.Model;
using VoiceBox.Asr.FireRedAsr2.Pump;
using VoiceBox.Asr.FireRedAsr2.Session;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Asr.FireRedAsr2
{
    /// <summary>
    /// FireRed ASR service implementing <see cref="IStreamingAsrService"/> in final-only mode.
    /// Owns the loaded recognizer (a single ONNX model shared across sessions), while the base
    /// service manages session lifetimes. Audio features are extracted incrementally on the pump,
    /// and a single full-utterance inference pass at <see cref="AsrServiceBase.FinishSessionAsync"/>
    /// publishes the final <see cref="AsrResult"/> to <see cref="StreamResultsAsync"/>.
    /// </summary>
    public sealed class FireRed2AsrService : AsrServiceBase, IStreamingAsrService
    {
        private readonly FireRed2AsrOptions _options;
        private readonly ILogger<FireRed2AsrService> _logger;
        private readonly OfflineRecognizer _recognizer;
        private readonly SemaphoreSlim _recognitionGate;

        public FireRed2AsrService(IOptions<FireRed2AsrOptions> options, ILogger<FireRed2AsrService>? logger = null)
            : this(options, new FileSystemOfflineRecognizerFactory(), logger)
        {
        }

        internal FireRed2AsrService(
            IOptions<FireRed2AsrOptions> options,
            IOfflineRecognizerFactory recognizerFactory,
            ILogger<FireRed2AsrService>? logger = null)
            : base(GetMaxConcurrentSessions(options))
        {
            ArgumentNullException.ThrowIfNull(options);
            ArgumentNullException.ThrowIfNull(recognizerFactory);

            _options = options.Value ?? throw new ArgumentNullException(nameof(options));
            _logger = logger ?? NullLogger<FireRed2AsrService>.Instance;

            ValidateOptions(_options);

            _recognizer = recognizerFactory.Create(_options);
            _recognitionGate = new SemaphoreSlim(_options.MaxConcurrentRecognitions, _options.MaxConcurrentRecognitions);
        }

        public IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
            EnsureServiceActive();

            if (!TryGetSession<FireRedSession>(sessionId, out var session))
                throw new InvalidOperationException($"Session not found: {sessionId}");

            return session.ReadResults(ct);
        }

        protected override AsrSession CreateSession(string sessionId)
        {
            OfflineStream stream = _recognizer.CreateOfflineStream();
            try
            {
                return new FireRedSession(sessionId, stream, _options.MaxBufferChunks, _recognizer, _recognitionGate, _options.FinishDrainTimeout, _logger);
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        protected override void DisposeProvider()
        {
            try { _recognizer.Dispose(); }
            finally { _recognitionGate.Dispose(); }
        }

        private static void ValidateOptions(FireRed2AsrOptions options)
        {
            if (options.MaxBufferChunks < 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxBufferChunks must be ≥ 1.");
            if (options.MaxConcurrentSessions < 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxConcurrentSessions must be ≥ 1.");
            if (options.MaxConcurrentRecognitions < 1)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxConcurrentRecognitions must be ≥ 1.");
            if (options.FinishDrainTimeout < TimeSpan.Zero)
                throw new ArgumentOutOfRangeException(nameof(options), "FinishDrainTimeout must be >= 0.");
        }

        private static int GetMaxConcurrentSessions(IOptions<FireRed2AsrOptions> options)
        {
            ArgumentNullException.ThrowIfNull(options);
            return options.Value?.MaxConcurrentSessions
                ?? throw new ArgumentException("FireRed2AsrOptions cannot be null.", nameof(options));
        }
    }
}
