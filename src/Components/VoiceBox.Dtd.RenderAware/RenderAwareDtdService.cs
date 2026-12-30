using Microsoft.Extensions.Options;
using VoiceBox.Dtd.RenderAware.Internal;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Dtd.RenderAware;

/// <summary>
/// Production streaming service for the render-aware near-end double-talk detector (Contract v1 and Contract v2.1).
/// Public operations are serialized so reset, speaker updates, and disposal cannot race native inference.
/// </summary>
public sealed class RenderAwareDtdService : IRenderAwareDtdService
{
    private const int HopLengthSamples = 320;
    private const int SmoothingWindowSize = 3;

    private readonly object _sync = new();
    private readonly float _decisionThreshold;
    private readonly float _targetDecisionThreshold;
    private readonly StreamingOverlapBuffer _microphoneWindow;
    private readonly StreamingOverlapBuffer _renderWindow;
    private readonly StreamingOverlapBuffer _postAecWindow;
    private readonly RenderAwareDtdOnnxRunner _runner;
    private readonly float[] _smoothingRing;
    private readonly float[] _targetSmoothingRing;
    private int _smoothingWriteIndex;
    private int _smoothingCount;
    private double _smoothingSum;
    private int _targetSmoothingWriteIndex;
    private int _targetSmoothingCount;
    private double _targetSmoothingSum;
    private long _inputHopCount;
    private long _frameCount;
    private bool _disposed;

    public RenderAwareDtdService(IOptions<RenderAwareDtdOptions> options)
        : this((options ?? throw new ArgumentNullException(nameof(options))).Value ?? throw new ArgumentException("Render-aware DTD options value cannot be null.", nameof(options)))
    {
    }

    public RenderAwareDtdService(RenderAwareDtdOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();

        _decisionThreshold = options.Threshold;
        _targetDecisionThreshold = options.TargetThreshold;
        _microphoneWindow = new StreamingOverlapBuffer(HopLengthSamples);
        _renderWindow = new StreamingOverlapBuffer(HopLengthSamples);
        _postAecWindow = new StreamingOverlapBuffer(HopLengthSamples);
        _smoothingRing = new float[SmoothingWindowSize];
        _targetSmoothingRing = new float[SmoothingWindowSize];
        // The rolling windows are the ORT input storage, avoiding a second full-window copy.
        _runner = new RenderAwareDtdOnnxRunner(options.ResolveModelPath(), options, _microphoneWindow.WindowBuffer, _renderWindow.WindowBuffer, _postAecWindow.WindowBuffer);
    }

    public int HopLength => HopLengthSamples;
    public int WindowLength => RenderAwareDtdOnnxRunner.WindowLengthSamples;
    public uint SampleRate => RenderAwareDtdOptions.RequiredSampleRate;
    public uint ChannelCount => RenderAwareDtdOptions.RequiredChannelCount;
    public bool SupportsSpeakerConditioning => _runner.SupportsSpeakerConditioning;
    public bool HasActiveSpeakerProfile
    {
        get
        {
            lock (_sync)
                return !_disposed && _runner.HasActiveSpeakerProfile;
        }
    }

    public int SpeakerEmbeddingDimension => _runner.SpeakerEmbeddingDimension;
    public string? ExpectedSpeakerEncoderSha256 => _runner.ExpectedSpeakerEncoderSha256;
    public string? ExpectedSpeakerEncoderId => _runner.ExpectedSpeakerEncoderId;
    public int? ExpectedEnrollmentWindowMs => _runner.ExpectedEnrollmentWindowMs;

    /// <summary>Recurrent-state element count of the loaded general near-end backbone (layers * hidden).</summary>
    internal int StateSize => _runner.StateLength;

    /// <summary>
    /// Processes one synchronized microphone/render hop without a post-AEC residual tap.
    /// Returns <see langword="null"/> when the overlap window is not ready.
    /// </summary>
    public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        => Process(microphone, render, ReadOnlySpan<float>.Empty, hasAfterAec: false, channels, sampleRate);

    /// <summary>
    /// Processes one synchronized microphone, render, and optional pure-linear post-AEC residual hop.
    /// Returns <see langword="null"/> when the overlap window is not ready.
    /// </summary>
    public RenderAwareDtdObservation? Process(
        ReadOnlySpan<float> microphone,
        ReadOnlySpan<float> render,
        ReadOnlySpan<float> microphoneAfterAec,
        bool hasAfterAec,
        uint channels,
        uint sampleRate)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ValidateInput(microphone, render, microphoneAfterAec, hasAfterAec, channels, sampleRate);

            _inputHopCount++;
            bool microphoneReady = _microphoneWindow.Append(microphone);
            bool renderReady = _renderWindow.Append(render);
            bool postAecReady = false;
            if (hasAfterAec && !microphoneAfterAec.IsEmpty)
                postAecReady = _postAecWindow.Append(microphoneAfterAec);
            else
                _postAecWindow.Reset();

            if (!microphoneReady || !renderReady)
                return null;

            try
            {
                _runner.SetHasAfterAec(postAecReady);
                RenderAwareDtdRunResult result = _runner.RunInPlace();
                float smoothed = AddSmoothedProbability(result.NearEndProbability);
                float smoothedTarget = result.HasSpeakerConditioning ? AddSmoothedTargetProbability(result.TargetNearEndProbability) : 0f;
                bool isTargetActive = result.HasSpeakerConditioning && smoothedTarget >= _targetDecisionThreshold;
                _frameCount++;

                long hopTicks = TimeSpan.TicksPerSecond * HopLengthSamples / RenderAwareDtdOptions.RequiredSampleRate;
                return new RenderAwareDtdObservation(
                    result.NearEndProbability,
                    smoothed,
                    smoothed >= _decisionThreshold,
                    _frameCount,
                    TimeSpan.FromTicks((_inputHopCount - 1) * hopTicks),
                    TimeSpan.FromTicks(hopTicks),
                    result.TargetNearEndProbability,
                    smoothedTarget,
                    isTargetActive,
                    result.HasSpeakerConditioning);
            }
            catch
            {
                ResetLocked();
                throw;
            }
        }
    }

    public void SetSpeakerEmbedding(ReadOnlySpan<float> embedding)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_runner.SetSpeakerEmbedding(embedding))
                ResetTargetSmoothingLocked();
        }
    }

    public void ClearSpeakerEmbedding()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _runner.ClearSpeakerEmbedding();
            ResetTargetSmoothingLocked();
        }
    }

    public void ResetSpeakerState()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _runner.ResetSpeakerState();
            ResetTargetSmoothingLocked();
        }
    }

    public void Reset()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ResetLocked();
        }
    }

    public void Dispose()
    {
        lock (_sync)
        {
            if (_disposed)
                return;

            _disposed = true;
            _runner.Dispose();
            _microphoneWindow.Reset();
            _renderWindow.Reset();
            _postAecWindow.Reset();
            Array.Clear(_smoothingRing);
            Array.Clear(_targetSmoothingRing);
        }
    }

    internal void CopyCurrentStateTo(Span<float> destination)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _runner.CopyCurrentStateTo(destination);
        }
    }

    private static void ValidateInput(
        ReadOnlySpan<float> microphone,
        ReadOnlySpan<float> render,
        ReadOnlySpan<float> microphoneAfterAec,
        bool hasAfterAec,
        uint channels,
        uint sampleRate)
    {
        if (channels != RenderAwareDtdOptions.RequiredChannelCount)
            throw new NotSupportedException($"Render-aware DTD supports mono audio only, got {channels} channels.");

        if (sampleRate != RenderAwareDtdOptions.RequiredSampleRate)
            throw new NotSupportedException($"Render-aware DTD supports {RenderAwareDtdOptions.RequiredSampleRate} Hz only, got {sampleRate} Hz.");

        if (microphone.Length != HopLengthSamples)
            throw new ArgumentException($"Microphone hop length must be {HopLengthSamples}.", nameof(microphone));

        if (render.Length != HopLengthSamples)
            throw new ArgumentException($"Render hop length must be {HopLengthSamples}.", nameof(render));

        EnsureFinite(microphone, nameof(microphone));
        EnsureFinite(render, nameof(render));

        if (hasAfterAec && !microphoneAfterAec.IsEmpty)
        {
            if (microphoneAfterAec.Length != HopLengthSamples)
                throw new ArgumentException($"Post-AEC microphone hop length must be {HopLengthSamples}.", nameof(microphoneAfterAec));
            EnsureFinite(microphoneAfterAec, nameof(microphoneAfterAec));
        }
    }

    private static void EnsureFinite(ReadOnlySpan<float> samples, string parameterName)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            if (!float.IsFinite(samples[i]))
                throw new ArgumentException($"Audio samples must be finite; {parameterName}[{i}] is {samples[i]}.", parameterName);
        }
    }

    private float AddSmoothedProbability(float probability)
    {
        if (_smoothingCount == _smoothingRing.Length)
            _smoothingSum -= _smoothingRing[_smoothingWriteIndex];
        else
            _smoothingCount++;

        _smoothingRing[_smoothingWriteIndex] = probability;
        _smoothingSum += probability;
        if (++_smoothingWriteIndex == _smoothingRing.Length)
            _smoothingWriteIndex = 0;
        return Math.Clamp((float)(_smoothingSum / _smoothingCount), 0f, 1f);
    }

    private float AddSmoothedTargetProbability(float probability)
    {
        if (_targetSmoothingCount == _targetSmoothingRing.Length)
            _targetSmoothingSum -= _targetSmoothingRing[_targetSmoothingWriteIndex];
        else
            _targetSmoothingCount++;

        _targetSmoothingRing[_targetSmoothingWriteIndex] = probability;
        _targetSmoothingSum += probability;
        if (++_targetSmoothingWriteIndex == _targetSmoothingRing.Length)
            _targetSmoothingWriteIndex = 0;
        return Math.Clamp((float)(_targetSmoothingSum / _targetSmoothingCount), 0f, 1f);
    }

    private void ResetTargetSmoothingLocked()
    {
        Array.Clear(_targetSmoothingRing);
        _targetSmoothingWriteIndex = 0;
        _targetSmoothingCount = 0;
        _targetSmoothingSum = 0d;
    }

    private void ResetLocked()
    {
        _runner.Reset();
        _microphoneWindow.Reset();
        _renderWindow.Reset();
        _postAecWindow.Reset();
        Array.Clear(_smoothingRing);
        _smoothingWriteIndex = 0;
        _smoothingCount = 0;
        _smoothingSum = 0d;
        ResetTargetSmoothingLocked();
        _inputHopCount = 0;
        _frameCount = 0;
    }
}
