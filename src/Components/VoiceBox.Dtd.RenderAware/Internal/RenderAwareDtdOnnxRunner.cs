using Microsoft.ML.OnnxRuntime;
using VoiceBox.Core.Onnx;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Dtd.RenderAware.Internal;

/// <summary>
/// Fixed-shape ONNX runner supporting both Contract v1 (3-in/2-out general DTD) and Contract v2.1
/// (9-in/5-out dual-tap speaker-conditioned DTD) with reusable pinned tensors and double-buffered
/// A/B recurrent state. The owning service serializes all calls.
/// </summary>
internal sealed class RenderAwareDtdOnnxRunner : IDisposable
{
    internal const string MicrophoneInputName = "microphone";
    internal const string RenderInputName = "render";
    internal const string StateInputName = "state_in";
    internal const string ProbabilityOutputName = "nearend_probability";
    internal const string StateOutputName = "state_out";

    internal const string MicrophoneAfterAecInputName = "microphone_after_aec";
    internal const string HasAfterAecInputName = "has_after_aec";
    internal const string StateNearInputName = "state_near_in";
    internal const string StateSpkInputName = "state_spk_in";
    internal const string SpeakerEmbeddingInputName = "speaker_embedding";
    internal const string HasSpeakerInputName = "has_speaker";
    internal const string StateCmnInputName = "state_cmn_in";
    internal const string TargetProbabilityOutputName = "target_nearend_probability";
    internal const string StateNearOutputName = "state_near_out";
    internal const string StateSpkOutputName = "state_spk_out";
    internal const string StateCmnOutputName = "state_cmn_out";

    internal const int WindowLengthSamples = 640;

    private static readonly long[] AudioShape = [1, WindowLengthSamples];
    private static readonly long[] ScalarFlagShape = [1, 1];
    private static readonly long[] ProbabilityShape = [1, 1, 1];

    private readonly SessionOptions _sessionOptions;
    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions;
    private readonly float[] _stateNearA;
    private readonly float[] _stateNearB;
    private readonly float[] _probability;
    private readonly OrtValue _microphoneValue;
    private readonly OrtValue _renderValue;
    private readonly OrtValue _stateNearAValue;
    private readonly OrtValue _stateNearBValue;
    private readonly OrtValue _probabilityValue;

    // Contract v2.1 speaker-conditioned fields (null when Contract v1 is loaded).
    private readonly float[]? _hasAfterAec;
    private readonly float[]? _stateSpkA;
    private readonly float[]? _stateSpkB;
    private readonly float[]? _speakerEmbedding;
    private readonly float[]? _hasSpeaker;
    private readonly float[]? _stateCmnA;
    private readonly float[]? _stateCmnB;
    private readonly float[]? _targetProbability;
    private readonly OrtValue? _postAecValue;
    private readonly OrtValue? _hasAfterAecValue;
    private readonly OrtValue? _stateSpkAValue;
    private readonly OrtValue? _stateSpkBValue;
    private readonly OrtValue? _speakerEmbeddingValue;
    private readonly OrtValue? _hasSpeakerValue;
    private readonly OrtValue? _stateCmnAValue;
    private readonly OrtValue? _stateCmnBValue;
    private readonly OrtValue? _targetProbabilityValue;

    private readonly string[] _inputNames;
    private readonly string[] _outputNames;
    private readonly OrtValue[] _inputValues;
    private readonly OrtValue[] _outputValues;
    private readonly OrtIoBinding? _bindingAtoB;
    private readonly OrtIoBinding? _bindingBtoA;
    private bool _currentStateIsA = true;
    private bool _disposed;

    public RenderAwareDtdOnnxRunner(string modelPath, RenderAwareDtdOptions options, float[] microphoneWindow, float[] renderWindow, float[] postAecWindow)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(microphoneWindow);
        ArgumentNullException.ThrowIfNull(renderWindow);
        ArgumentNullException.ThrowIfNull(postAecWindow);

        if (microphoneWindow.Length != WindowLengthSamples)
            throw new ArgumentException($"Microphone window length must be {WindowLengthSamples}.", nameof(microphoneWindow));
        if (renderWindow.Length != WindowLengthSamples)
            throw new ArgumentException($"Render window length must be {WindowLengthSamples}.", nameof(renderWindow));
        if (postAecWindow.Length != WindowLengthSamples)
            throw new ArgumentException($"Post-AEC window length must be {WindowLengthSamples}.", nameof(postAecWindow));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Render-aware DTD ONNX model not found: {modelPath}", modelPath);

        SessionOptions? sessionOptions = null;
        InferenceSession? session = null;
        RunOptions? runOptions = null;
        OrtValue? microphoneValue = null;
        OrtValue? renderValue = null;
        OrtValue? stateNearAValue = null;
        OrtValue? stateNearBValue = null;
        OrtValue? probabilityValue = null;
        OrtValue? postAecValue = null;
        OrtValue? hasAfterAecValue = null;
        OrtValue? stateSpkAValue = null;
        OrtValue? stateSpkBValue = null;
        OrtValue? speakerEmbeddingValue = null;
        OrtValue? hasSpeakerValue = null;
        OrtValue? stateCmnAValue = null;
        OrtValue? stateCmnBValue = null;
        OrtValue? targetProbabilityValue = null;
        OrtIoBinding? bindingAtoB = null;
        OrtIoBinding? bindingBtoA = null;

        try
        {
            sessionOptions = OnnxSessionFactory.Create(options, SessionPurpose.StaticShapes);
            session = new InferenceSession(modelPath, sessionOptions);
            ContractInfo contract = ValidateContract(session, modelPath);
            runOptions = new RunOptions();

            SupportsSpeakerConditioning = contract.IsV2SpeakerConditioned;
            StateLength = checked(contract.StateNearShape[0] * contract.StateNearShape[2]);
            SpeakerStateLength = contract.IsV2SpeakerConditioned ? checked(contract.StateSpkShape![0] * contract.StateSpkShape[2]) : 0;
            CmnStateLength = contract.IsV2SpeakerConditioned ? contract.StateCmnShape![1] : 0;
            SpeakerEmbeddingDimension = contract.SpeakerEmbeddingDim;
            ExpectedSpeakerEncoderSha256 = contract.SpeakerEncoderSha256;
            ExpectedSpeakerEncoderId = contract.SpeakerEncoderId;
            ExpectedEnrollmentWindowMs = contract.EnrollmentWindowMs;

            long[] stateNearShape = [contract.StateNearShape[0], contract.StateNearShape[1], contract.StateNearShape[2]];
            var stateNearA = new float[StateLength];
            var stateNearB = new float[StateLength];
            var probability = new float[1];

            microphoneValue = OrtValue.CreateTensorValueFromMemory(microphoneWindow, AudioShape);
            renderValue = OrtValue.CreateTensorValueFromMemory(renderWindow, AudioShape);
            stateNearAValue = OrtValue.CreateTensorValueFromMemory(stateNearA, stateNearShape);
            stateNearBValue = OrtValue.CreateTensorValueFromMemory(stateNearB, stateNearShape);
            probabilityValue = OrtValue.CreateTensorValueFromMemory(probability, ProbabilityShape);

            bool useCpuBinding = options.ExecutionProvider == OnnxExecutionProvider.Cpu && options.SessionOptionsFactory is null;
            if (!contract.IsV2SpeakerConditioned)
            {
                _inputNames = [MicrophoneInputName, RenderInputName, StateInputName];
                _outputNames = [ProbabilityOutputName, StateOutputName];
                _inputValues = [microphoneValue, renderValue, stateNearAValue];
                _outputValues = [probabilityValue, stateNearBValue];

                if (useCpuBinding)
                {
                    bindingAtoB = session.CreateIoBinding();
                    BindV1(bindingAtoB, microphoneValue, renderValue, stateNearAValue, probabilityValue, stateNearBValue);
                    bindingBtoA = session.CreateIoBinding();
                    BindV1(bindingBtoA, microphoneValue, renderValue, stateNearBValue, probabilityValue, stateNearAValue);
                }
            }
            else
            {
                long[] stateSpkShape = [contract.StateSpkShape![0], contract.StateSpkShape[1], contract.StateSpkShape[2]];
                long[] embeddingShape = [1, contract.SpeakerEmbeddingDim];
                long[] cmnShape = [1, contract.StateCmnShape![1]];

                _hasAfterAec = new float[1];
                _stateSpkA = new float[SpeakerStateLength];
                _stateSpkB = new float[SpeakerStateLength];
                _speakerEmbedding = new float[SpeakerEmbeddingDimension];
                _hasSpeaker = new float[1];
                _stateCmnA = new float[CmnStateLength];
                _stateCmnB = new float[CmnStateLength];
                _targetProbability = new float[1];

                postAecValue = OrtValue.CreateTensorValueFromMemory(postAecWindow, AudioShape);
                hasAfterAecValue = OrtValue.CreateTensorValueFromMemory(_hasAfterAec, ScalarFlagShape);
                stateSpkAValue = OrtValue.CreateTensorValueFromMemory(_stateSpkA, stateSpkShape);
                stateSpkBValue = OrtValue.CreateTensorValueFromMemory(_stateSpkB, stateSpkShape);
                speakerEmbeddingValue = OrtValue.CreateTensorValueFromMemory(_speakerEmbedding, embeddingShape);
                hasSpeakerValue = OrtValue.CreateTensorValueFromMemory(_hasSpeaker, ScalarFlagShape);
                stateCmnAValue = OrtValue.CreateTensorValueFromMemory(_stateCmnA, cmnShape);
                stateCmnBValue = OrtValue.CreateTensorValueFromMemory(_stateCmnB, cmnShape);
                targetProbabilityValue = OrtValue.CreateTensorValueFromMemory(_targetProbability, ProbabilityShape);

                _inputNames =
                [
                    MicrophoneInputName,
                    RenderInputName,
                    MicrophoneAfterAecInputName,
                    HasAfterAecInputName,
                    StateNearInputName,
                    StateSpkInputName,
                    SpeakerEmbeddingInputName,
                    HasSpeakerInputName,
                    StateCmnInputName,
                ];
                _outputNames =
                [
                    ProbabilityOutputName,
                    TargetProbabilityOutputName,
                    StateNearOutputName,
                    StateSpkOutputName,
                    StateCmnOutputName,
                ];
                _inputValues =
                [
                    microphoneValue,
                    renderValue,
                    postAecValue,
                    hasAfterAecValue,
                    stateNearAValue,
                    stateSpkAValue,
                    speakerEmbeddingValue,
                    hasSpeakerValue,
                    stateCmnAValue,
                ];
                _outputValues =
                [
                    probabilityValue,
                    targetProbabilityValue,
                    stateNearBValue,
                    stateSpkBValue,
                    stateCmnBValue,
                ];

                if (useCpuBinding)
                {
                    bindingAtoB = session.CreateIoBinding();
                    BindV2(
                        bindingAtoB,
                        microphoneValue,
                        renderValue,
                        postAecValue,
                        hasAfterAecValue,
                        stateNearAValue,
                        stateSpkAValue,
                        speakerEmbeddingValue,
                        hasSpeakerValue,
                        stateCmnAValue,
                        probabilityValue,
                        targetProbabilityValue,
                        stateNearBValue,
                        stateSpkBValue,
                        stateCmnBValue);
                    bindingBtoA = session.CreateIoBinding();
                    BindV2(
                        bindingBtoA,
                        microphoneValue,
                        renderValue,
                        postAecValue,
                        hasAfterAecValue,
                        stateNearBValue,
                        stateSpkBValue,
                        speakerEmbeddingValue,
                        hasSpeakerValue,
                        stateCmnBValue,
                        probabilityValue,
                        targetProbabilityValue,
                        stateNearAValue,
                        stateSpkAValue,
                        stateCmnAValue);
                }
            }

            _sessionOptions = sessionOptions;
            _session = session;
            _runOptions = runOptions;
            _stateNearA = stateNearA;
            _stateNearB = stateNearB;
            _probability = probability;
            _microphoneValue = microphoneValue;
            _renderValue = renderValue;
            _stateNearAValue = stateNearAValue;
            _stateNearBValue = stateNearBValue;
            _probabilityValue = probabilityValue;
            _postAecValue = postAecValue;
            _hasAfterAecValue = hasAfterAecValue;
            _stateSpkAValue = stateSpkAValue;
            _stateSpkBValue = stateSpkBValue;
            _speakerEmbeddingValue = speakerEmbeddingValue;
            _hasSpeakerValue = hasSpeakerValue;
            _stateCmnAValue = stateCmnAValue;
            _stateCmnBValue = stateCmnBValue;
            _targetProbabilityValue = targetProbabilityValue;
            _bindingAtoB = bindingAtoB;
            _bindingBtoA = bindingBtoA;
        }
        catch
        {
            bindingBtoA?.Dispose();
            bindingAtoB?.Dispose();
            targetProbabilityValue?.Dispose();
            stateCmnBValue?.Dispose();
            stateCmnAValue?.Dispose();
            hasSpeakerValue?.Dispose();
            speakerEmbeddingValue?.Dispose();
            stateSpkBValue?.Dispose();
            stateSpkAValue?.Dispose();
            hasAfterAecValue?.Dispose();
            postAecValue?.Dispose();
            probabilityValue?.Dispose();
            stateNearBValue?.Dispose();
            stateNearAValue?.Dispose();
            renderValue?.Dispose();
            microphoneValue?.Dispose();
            runOptions?.Dispose();
            session?.Dispose();
            sessionOptions?.Dispose();
            throw;
        }
    }

    internal bool SupportsSpeakerConditioning { get; }
    internal bool HasActiveSpeakerProfile => _hasSpeaker is not null && _hasSpeaker[0] > 0.5f;
    internal int StateLength { get; }
    internal int SpeakerStateLength { get; }
    internal int CmnStateLength { get; }
    internal int SpeakerEmbeddingDimension { get; }
    internal string? ExpectedSpeakerEncoderSha256 { get; }

    internal string? ExpectedSpeakerEncoderId { get; }

    internal int? ExpectedEnrollmentWindowMs { get; }

    public void SetHasAfterAec(bool hasAfterAec)
    {
        if (_hasAfterAec is not null)
            _hasAfterAec[0] = hasAfterAec ? 1f : 0f;
    }

    public bool SetSpeakerEmbedding(ReadOnlySpan<float> embedding)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsSpeakerConditioning || _speakerEmbedding is null || _hasSpeaker is null)
            throw new NotSupportedException("The loaded render-aware DTD model does not support speaker conditioning (Contract v2.1 required).");
        if (embedding.Length != SpeakerEmbeddingDimension)
            throw new ArgumentException($"Speaker embedding length must be {SpeakerEmbeddingDimension}, got {embedding.Length}.", nameof(embedding));

        double sumSq = 0.0;
        for (int i = 0; i < embedding.Length; i++)
        {
            float v = embedding[i];
            if (!float.IsFinite(v))
                throw new ArgumentException($"Speaker embedding must contain only finite values; element [{i}] is {v}.", nameof(embedding));
            sumSq += (double)v * v;
        }

        if (!(sumSq > 1e-12) || !double.IsFinite(sumSq))
            throw new ArgumentException("Speaker embedding norm must be positive and finite.", nameof(embedding));

        float invNorm = (float)(1.0 / Math.Sqrt(sumSq));
        bool wasActive = _hasSpeaker[0] > 0.5f;
        double cosine = 0.0;
        for (int i = 0; i < embedding.Length; i++)
        {
            float normalized = embedding[i] * invNorm;
            if (wasActive)
                cosine += (double)_speakerEmbedding[i] * normalized;
            _speakerEmbedding[i] = normalized;
        }

        _hasSpeaker[0] = 1f;
        bool speakerChanged = !wasActive || cosine < 0.9999;
        if (speakerChanged)
            ResetSpeakerState();
        return speakerChanged;
    }

    public void ClearSpeakerEmbedding()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsSpeakerConditioning || _speakerEmbedding is null || _hasSpeaker is null)
            return;

        Array.Clear(_speakerEmbedding);
        _hasSpeaker[0] = 0f;
        ResetSpeakerState();
    }

    public void ResetSpeakerState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsSpeakerConditioning)
            return;

        Array.Clear(_stateSpkA!);
        Array.Clear(_stateSpkB!);
        Array.Clear(_targetProbability!);
    }

    public RenderAwareDtdRunResult RunInPlace()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_bindingAtoB is not null)
            _session.RunWithBinding(_runOptions, _currentStateIsA ? _bindingAtoB : _bindingBtoA!);
        else
            _session.Run(_runOptions, _inputNames, _inputValues, _outputNames, _outputValues);

        float probability = _probability[0];
        if (!float.IsFinite(probability))
            throw new InvalidOperationException("Render-aware DTD model returned a non-finite probability.");

        float[] nextNearState = _currentStateIsA ? _stateNearB : _stateNearA;
        EnsureFiniteArray(nextNearState, "near-end state");

        float targetProbability = 0f;
        bool hasSpeaker = false;
        if (SupportsSpeakerConditioning)
        {
            targetProbability = _targetProbability![0];
            if (!float.IsFinite(targetProbability))
                throw new InvalidOperationException("Speaker-conditioned DTD model returned a non-finite target probability.");

            EnsureFiniteArray(_currentStateIsA ? _stateSpkB! : _stateSpkA!, "speaker state");
            EnsureFiniteArray(_currentStateIsA ? _stateCmnB! : _stateCmnA!, "CMN state");

            hasSpeaker = _hasSpeaker![0] > 0.5f;
            targetProbability = hasSpeaker ? Math.Clamp(targetProbability, 0f, 1f) : 0f;

            (_inputValues[4], _outputValues[2]) = (_outputValues[2], _inputValues[4]);
            (_inputValues[5], _outputValues[3]) = (_outputValues[3], _inputValues[5]);
            (_inputValues[8], _outputValues[4]) = (_outputValues[4], _inputValues[8]);
        }
        else
        {
            (_inputValues[2], _outputValues[1]) = (_outputValues[1], _inputValues[2]);
        }

        _currentStateIsA = !_currentStateIsA;
        return new RenderAwareDtdRunResult(Math.Clamp(probability, 0f, 1f), targetProbability, hasSpeaker);
    }

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Array.Clear(_stateNearA);
        Array.Clear(_stateNearB);
        Array.Clear(_probability);
        if (SupportsSpeakerConditioning)
        {
            Array.Clear(_stateSpkA!);
            Array.Clear(_stateSpkB!);
            Array.Clear(_stateCmnA!);
            Array.Clear(_stateCmnB!);
            Array.Clear(_targetProbability!);
            _hasAfterAec![0] = 0f;
            _inputValues[4] = _stateNearAValue;
            _outputValues[2] = _stateNearBValue;
            _inputValues[5] = _stateSpkAValue!;
            _outputValues[3] = _stateSpkBValue!;
            _inputValues[8] = _stateCmnAValue!;
            _outputValues[4] = _stateCmnBValue!;
        }
        else
        {
            _inputValues[2] = _stateNearAValue;
            _outputValues[1] = _stateNearBValue;
        }

        _currentStateIsA = true;
    }

    internal void CopyCurrentStateTo(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length != StateLength)
            throw new ArgumentException($"State destination length must be {StateLength}.", nameof(destination));

        (_currentStateIsA ? _stateNearA : _stateNearB).CopyTo(destination);
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        _bindingBtoA?.Dispose();
        _bindingAtoB?.Dispose();
        _targetProbabilityValue?.Dispose();
        _stateCmnBValue?.Dispose();
        _stateCmnAValue?.Dispose();
        _hasSpeakerValue?.Dispose();
        _speakerEmbeddingValue?.Dispose();
        _stateSpkBValue?.Dispose();
        _stateSpkAValue?.Dispose();
        _hasAfterAecValue?.Dispose();
        _postAecValue?.Dispose();
        _probabilityValue.Dispose();
        _stateNearBValue.Dispose();
        _stateNearAValue.Dispose();
        _renderValue.Dispose();
        _microphoneValue.Dispose();
        _runOptions.Dispose();
        _session.Dispose();
        _sessionOptions.Dispose();
    }

    private static void EnsureFiniteArray(float[] values, string name)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new InvalidOperationException($"Render-aware DTD model returned non-finite {name} at index {i}.");
        }
    }

    private static void BindV1(OrtIoBinding binding, OrtValue microphone, OrtValue render, OrtValue stateInput, OrtValue probability, OrtValue stateOutput)
    {
        binding.BindInput(MicrophoneInputName, microphone);
        binding.BindInput(RenderInputName, render);
        binding.BindInput(StateInputName, stateInput);
        binding.BindOutput(ProbabilityOutputName, probability);
        binding.BindOutput(StateOutputName, stateOutput);
    }

    private static void BindV2(
        OrtIoBinding binding,
        OrtValue microphone,
        OrtValue render,
        OrtValue postAec,
        OrtValue hasAfterAec,
        OrtValue stateNearIn,
        OrtValue stateSpkIn,
        OrtValue speakerEmbedding,
        OrtValue hasSpeaker,
        OrtValue stateCmnIn,
        OrtValue probability,
        OrtValue targetProbability,
        OrtValue stateNearOut,
        OrtValue stateSpkOut,
        OrtValue stateCmnOut)
    {
        binding.BindInput(MicrophoneInputName, microphone);
        binding.BindInput(RenderInputName, render);
        binding.BindInput(MicrophoneAfterAecInputName, postAec);
        binding.BindInput(HasAfterAecInputName, hasAfterAec);
        binding.BindInput(StateNearInputName, stateNearIn);
        binding.BindInput(StateSpkInputName, stateSpkIn);
        binding.BindInput(SpeakerEmbeddingInputName, speakerEmbedding);
        binding.BindInput(HasSpeakerInputName, hasSpeaker);
        binding.BindInput(StateCmnInputName, stateCmnIn);
        binding.BindOutput(ProbabilityOutputName, probability);
        binding.BindOutput(TargetProbabilityOutputName, targetProbability);
        binding.BindOutput(StateNearOutputName, stateNearOut);
        binding.BindOutput(StateSpkOutputName, stateSpkOut);
        binding.BindOutput(StateCmnOutputName, stateCmnOut);
    }

    private static ContractInfo ValidateContract(InferenceSession session, string modelPath)
    {
        int inputCount = session.InputMetadata.Count;
        int outputCount = session.OutputMetadata.Count;
        if (inputCount == 3 && outputCount == 2)
        {
            RequireFloatTensor(session.InputMetadata, MicrophoneInputName, [1, WindowLengthSamples], "input", modelPath);
            RequireFloatTensor(session.InputMetadata, RenderInputName, [1, WindowLengthSamples], "input", modelPath);
            int[] stateShape = Require3DStateShape(session.InputMetadata, StateInputName, "input", modelPath);
            RequireFloatTensor(session.OutputMetadata, ProbabilityOutputName, [1, 1, 1], "output", modelPath);
            RequireFloatTensor(session.OutputMetadata, StateOutputName, stateShape, "output", modelPath);

            IReadOnlyDictionary<string, string> metadata = session.ModelMetadata.CustomMetadataMap;
            RequireMetadata(metadata, "model_type", "render-aware-nearend-dtd", modelPath);
            RequireMetadata(metadata, "sample_rate", "16000", modelPath);
            RequireMetadata(metadata, "frame_length", "640", modelPath);
            RequireMetadata(metadata, "hop_length", "320", modelPath);
            RequireMetadata(metadata, "state_shape", string.Join(",", stateShape), modelPath);
            return new ContractInfo(false, stateShape, null, null, 0, null);
        }

        if (inputCount == 9 && outputCount == 5)
        {
            RequireFloatTensor(session.InputMetadata, MicrophoneInputName, [1, WindowLengthSamples], "input", modelPath);
            RequireFloatTensor(session.InputMetadata, RenderInputName, [1, WindowLengthSamples], "input", modelPath);
            RequireFloatTensor(session.InputMetadata, MicrophoneAfterAecInputName, [1, WindowLengthSamples], "input", modelPath);
            RequireFloatTensor(session.InputMetadata, HasAfterAecInputName, [1, 1], "input", modelPath);
            int[] stateNearShape = Require3DStateShape(session.InputMetadata, StateNearInputName, "input", modelPath);
            int[] stateSpkShape = Require3DStateShape(session.InputMetadata, StateSpkInputName, "input", modelPath);
            int[] embShape = Require2DShape(session.InputMetadata, SpeakerEmbeddingInputName, "input", modelPath);
            RequireFloatTensor(session.InputMetadata, HasSpeakerInputName, [1, 1], "input", modelPath);
            int[] cmnShape = Require2DShape(session.InputMetadata, StateCmnInputName, "input", modelPath);

            RequireFloatTensor(session.OutputMetadata, ProbabilityOutputName, [1, 1, 1], "output", modelPath);
            RequireFloatTensor(session.OutputMetadata, TargetProbabilityOutputName, [1, 1, 1], "output", modelPath);
            RequireFloatTensor(session.OutputMetadata, StateNearOutputName, stateNearShape, "output", modelPath);
            RequireFloatTensor(session.OutputMetadata, StateSpkOutputName, stateSpkShape, "output", modelPath);
            RequireFloatTensor(session.OutputMetadata, StateCmnOutputName, cmnShape, "output", modelPath);

            IReadOnlyDictionary<string, string> metadata = session.ModelMetadata.CustomMetadataMap;
            RequireMetadata(metadata, "model_type", "speaker-conditioned-render-aware-dtd", modelPath);
            RequireMetadata(metadata, "model_version", "2.1", modelPath);
            RequireMetadata(metadata, "speaker_conditioning", "true", modelPath);
            RequireMetadata(metadata, "dual_tap_after_aec", "true", modelPath);
            RequireMetadata(metadata, "sample_rate", "16000", modelPath);
            RequireMetadata(metadata, "frame_length", "640", modelPath);
            RequireMetadata(metadata, "hop_length", "320", modelPath);
            RequireMetadata(metadata, "state_near_shape", string.Join(",", stateNearShape), modelPath);
            RequireMetadata(metadata, "state_spk_shape", string.Join(",", stateSpkShape), modelPath);
            RequireMetadata(metadata, "state_cmn_shape", string.Join(",", cmnShape), modelPath);
            RequireMetadata(metadata, "speaker_embedding_dim", embShape[1].ToString(), modelPath);
            metadata.TryGetValue("speaker_encoder_sha256", out string? encoderSha);
            metadata.TryGetValue("speaker_encoder_id", out string? encoderId);
            int? enrollmentWindowMs = metadata.TryGetValue("enrollment_window_ms", out string? windowStr)
                && int.TryParse(windowStr, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int parsedWindowMs)
                && parsedWindowMs >= 0
                ? parsedWindowMs
                : null;
            return new ContractInfo(
                true,
                stateNearShape,
                stateSpkShape,
                cmnShape,
                embShape[1],
                string.IsNullOrWhiteSpace(encoderSha) ? null : encoderSha,
                string.IsNullOrWhiteSpace(encoderId) ? null : encoderId,
                enrollmentWindowMs);
        }

        throw new InvalidOperationException(
            $"Unexpected render-aware DTD signature in '{modelPath}': expected Contract v1 (3 inputs / 2 outputs) or Contract v2.1 (9 inputs / 5 outputs), " +
            $"got {inputCount} and {outputCount}.");
    }

    private static int[] Require3DStateShape(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, string kind, string modelPath)
    {
        if (!metadata.TryGetValue(name, out NodeMetadata? node))
            throw new InvalidOperationException($"Render-aware DTD {kind} '{name}' is missing from '{modelPath}'.");

        int[] dimensions = node.Dimensions;
        if (node.ElementType != typeof(float) || dimensions.Length != 3 || dimensions[0] < 1 || dimensions[1] != 1 || dimensions[2] < 1)
        {
            throw new InvalidOperationException(
                $"Render-aware DTD {kind} '{name}' must be a float32 streaming state [layers,1,hidden], got {node.ElementType.Name} " +
                $"[{string.Join(",", dimensions)}] in '{modelPath}'.");
        }

        return dimensions;
    }

    private static int[] Require2DShape(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, string kind, string modelPath)
    {
        if (!metadata.TryGetValue(name, out NodeMetadata? node))
            throw new InvalidOperationException($"Render-aware DTD {kind} '{name}' is missing from '{modelPath}'.");

        int[] dimensions = node.Dimensions;
        if (node.ElementType != typeof(float) || dimensions.Length != 2 || dimensions[0] != 1 || dimensions[1] < 1)
        {
            throw new InvalidOperationException(
                $"Render-aware DTD {kind} '{name}' must be a float32 [1,dim] tensor, got {node.ElementType.Name} " +
                $"[{string.Join(",", dimensions)}] in '{modelPath}'.");
        }

        return dimensions;
    }

    private static void RequireFloatTensor(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, int[] expectedShape, string kind, string modelPath)
    {
        if (!metadata.TryGetValue(name, out NodeMetadata? node))
            throw new InvalidOperationException($"Render-aware DTD {kind} '{name}' is missing from '{modelPath}'.");

        if (node.ElementType != typeof(float) || !node.Dimensions.SequenceEqual(expectedShape))
        {
            throw new InvalidOperationException(
                $"Render-aware DTD {kind} '{name}' must be float32 [{string.Join(",", expectedShape)}], got {node.ElementType.Name} " +
                $"[{string.Join(",", node.Dimensions)}] in '{modelPath}'.");
        }
    }

    private static void RequireMetadata(IReadOnlyDictionary<string, string> metadata, string key, string expected, string modelPath)
    {
        if (!metadata.TryGetValue(key, out string? actual) || !string.Equals(actual, expected, StringComparison.Ordinal))
            throw new InvalidOperationException($"Render-aware DTD metadata '{key}' must be '{expected}', got '{actual ?? "<missing>"}' in '{modelPath}'.");
    }

    private readonly record struct ContractInfo(
        bool IsV2SpeakerConditioned,
        int[] StateNearShape,
        int[]? StateSpkShape,
        int[]? StateCmnShape,
        int SpeakerEmbeddingDim,
        string? SpeakerEncoderSha256,
        string? SpeakerEncoderId = null,
        int? EnrollmentWindowMs = null);
}
