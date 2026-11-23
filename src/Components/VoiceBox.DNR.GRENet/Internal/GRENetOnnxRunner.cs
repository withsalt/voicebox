using Microsoft.ML.OnnxRuntime;
using VoiceBox.Core.Onnx;
using VoiceBox.DNR.GRENet.Models;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Stateful one-frame GRE-Net CPU ONNX runner.
/// Pre-allocates double-buffered host tensors for full-state caches and persistent rings
/// for frame-delta caches so per-hop inference performs zero managed or native tensor allocations.
/// </summary>
internal sealed class GRENetCpuOnnxRunner : IGRENetOnnxRunner
{
    private const int ExpectedFrequencyBins = 201;

    private readonly InferenceSession _session;
    private readonly SessionOptions _sessionOptions;
    private readonly RunOptions _runOptions;
    private readonly string[] _inputNames;
    private readonly string[] _outputNames;
    private readonly float[] _ampInput;
    private readonly float[] _phaseInput;
    private readonly float[] _ampOutput;
    private readonly float[] _phaseOutput;
    private readonly float[] _complexOutput;
    private readonly OrtValue _ampValue;
    private readonly OrtValue _phaseValue;
    private readonly OrtValue _ampOutputValue;
    private readonly OrtValue _phaseOutputValue;
    private readonly OrtValue _complexOutputValue;
    private readonly float[][][] _cacheBuffers;
    private readonly OrtValue[][] _cacheValues;
    private readonly OrtValue[][] _inputValues;
    private readonly OrtValue[][] _outputValues;
    private readonly AttentionRing?[] _attentionRings;
    private readonly int _cacheCount;
    private int _bank;
    private bool _disposed;

    public GRENetCpuOnnxRunner(string modelPath, GRENetOptions onnxOptions)
    {
        ArgumentNullException.ThrowIfNull(onnxOptions);
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"GRE-Net model file not found: {modelPath}", modelPath);
        }

        _sessionOptions = OnnxSessionFactory.Create(onnxOptions, SessionPurpose.StaticShapes);
        try
        {
            _session = new InferenceSession(modelPath, _sessionOptions);
            _runOptions = new RunOptions();
            var inputs = _session.InputMetadata;
            var outputs = _session.OutputMetadata;
            // Supports 29-input streamlined exports as well as legacy 31- and 35-input exports.
            if (inputs.Count is not (29 or 31 or 35) || outputs.Count != inputs.Count + 1)
            {
                throw new InvalidOperationException($"Unsupported GRE-Net signature: {inputs.Count} inputs, {outputs.Count} outputs.");
            }

            _inputNames = inputs.Keys.ToArray();
            _outputNames = outputs.Keys.ToArray();
            RequireName(_inputNames[0], "noisy_amp_t");
            RequireName(_inputNames[1], "noisy_pha_t");
            RequireName(_outputNames[0], "denoised_amp_t");
            RequireName(_outputNames[1], "denoised_pha_t");

            FrequencyBins = ResolveFrequencyBins(inputs[_inputNames[0]]);
            if (FrequencyBins != ExpectedFrequencyBins)
            {
                throw new InvalidOperationException(
                    $"GRE-Net model must expose {ExpectedFrequencyBins} frequency bins, got {FrequencyBins}.");
            }

            (_ampInput, _ampValue) = AllocateHostTensor(inputs[_inputNames[0]], FrequencyBins);
            (_phaseInput, _phaseValue) = AllocateHostTensor(inputs[_inputNames[1]], FrequencyBins);
            (_ampOutput, _ampOutputValue) = AllocateHostTensor(outputs[_outputNames[0]], FrequencyBins);
            (_phaseOutput, _phaseOutputValue) = AllocateHostTensor(outputs[_outputNames[1]], FrequencyBins);
            (_complexOutput, _complexOutputValue) = AllocateHostTensor(outputs[_outputNames[2]], FrequencyBins);

            _cacheCount = _inputNames.Length - 2;
            _attentionRings = new AttentionRing?[_cacheCount];
            _cacheBuffers = new float[2][][];
            _cacheValues = new OrtValue[2][];
            for (int bank = 0; bank < 2; bank++)
            {
                _cacheBuffers[bank] = new float[_cacheCount][];
                _cacheValues[bank] = new OrtValue[_cacheCount];
            }

            for (int i = 0; i < _cacheCount; i++)
            {
                string inputName = _inputNames[i + 2];
                string outputName = _outputNames[i + 3];
                NodeMetadata inputMeta = inputs[inputName];
                long[] inputShape = ResolveShape(inputMeta, FrequencyBins);
                int inputLength = ComputeElementCount(inputShape);
                _cacheBuffers[0][i] = new float[inputLength];
                _cacheValues[0][i] = OrtValue.CreateTensorValueFromMemory(_cacheBuffers[0][i], inputShape);

                if (outputName == $"{inputName}_frame")
                {
                    long[] frameShape = ResolveShape(outputs[outputName], FrequencyBins);
                    if (inputShape.Length != 3 || frameShape.Length != 2 ||
                        frameShape[0] != inputShape[0] || frameShape[1] != inputShape[2])
                    {
                        throw new InvalidOperationException($"Invalid GRE-Net attention ring shape for '{inputName}'.");
                    }

                    int frameLength = ComputeElementCount(frameShape);
                    _cacheBuffers[1][i] = new float[frameLength];
                    _cacheValues[1][i] = OrtValue.CreateTensorValueFromMemory(_cacheBuffers[1][i], frameShape);
                    _attentionRings[i] = new AttentionRing(_cacheBuffers[0][i], (int)inputShape[1], (int)inputShape[2]);
                }
                else
                {
                    _cacheBuffers[1][i] = new float[inputLength];
                    _cacheValues[1][i] = OrtValue.CreateTensorValueFromMemory(_cacheBuffers[1][i], inputShape);
                }
            }

            _inputValues = new OrtValue[2][];
            _outputValues = new OrtValue[2][];
            for (int bank = 0; bank < 2; bank++)
            {
                int outputBank = 1 - bank;
                _inputValues[bank] = new OrtValue[_inputNames.Length];
                _inputValues[bank][0] = _ampValue;
                _inputValues[bank][1] = _phaseValue;
                _outputValues[bank] = new OrtValue[_outputNames.Length];
                _outputValues[bank][0] = _ampOutputValue;
                _outputValues[bank][1] = _phaseOutputValue;
                _outputValues[bank][2] = _complexOutputValue;
                for (int i = 0; i < _cacheCount; i++)
                {
                    bool isRing = _attentionRings[i] is not null;
                    _inputValues[bank][i + 2] = _cacheValues[isRing ? 0 : bank][i];
                    _outputValues[bank][i + 3] = _cacheValues[isRing ? 1 : outputBank][i];
                }
            }
        }
        catch
        {
            DisposePartiallyInitialized();
            throw;
        }
    }

    public int FrequencyBins { get; }

    public void Run(ReadOnlySpan<float> amplitude, ReadOnlySpan<float> phase, Span<float> outputAmplitude, Span<float> outputPhase)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (amplitude.Length != FrequencyBins || phase.Length != FrequencyBins ||
            outputAmplitude.Length != FrequencyBins || outputPhase.Length != FrequencyBins)
        {
            throw new ArgumentException($"GRE-Net spectra must contain {FrequencyBins} bins.");
        }

        amplitude.CopyTo(_ampInput);
        phase.CopyTo(_phaseInput);
        _session.Run(_runOptions, _inputNames, _inputValues[_bank], _outputNames, _outputValues[_bank]);
        _ampOutput.AsSpan(0, FrequencyBins).CopyTo(outputAmplitude);
        _phaseOutput.AsSpan(0, FrequencyBins).CopyTo(outputPhase);

        for (int i = 0; i < _cacheCount; i++)
        {
            _attentionRings[i]?.Append(_cacheBuffers[1][i]);
        }

        _bank = 1 - _bank;
    }

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        for (int i = 0; i < _cacheCount; i++)
        {
            if (_attentionRings[i] is AttentionRing ring)
            {
                ring.Clear();
                Array.Clear(_cacheBuffers[1][i]);
            }
            else
            {
                Array.Clear(_cacheBuffers[0][i]);
                Array.Clear(_cacheBuffers[1][i]);
            }
        }

        _bank = 0;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        DisposeResources();
    }

    private sealed class AttentionRing(float[] buffer, int history, int width)
    {
        private int _slot;

        public void Append(ReadOnlySpan<float> frame)
        {
            int destination = _slot * width;
            for (int source = 0; source < frame.Length; source += width)
            {
                frame.Slice(source, width).CopyTo(buffer.AsSpan(destination, width));
                destination += history * width;
            }

            _slot = (_slot + 1) % history;
        }

        public void Clear()
        {
            Array.Clear(buffer);
            _slot = 0;
        }
    }

    private static (float[] Buffer, OrtValue Value) AllocateHostTensor(NodeMetadata metadata, int frequencyBins)
    {
        long[] shape = ResolveShape(metadata, frequencyBins);
        float[] buffer = new float[ComputeElementCount(shape)];
        return (buffer, OrtValue.CreateTensorValueFromMemory(buffer, shape));
    }

    private static int ComputeElementCount(long[] shape)
    {
        long total = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            total = checked(total * shape[i]);
        }

        return checked((int)total);
    }

    private static void RequireName(string actual, string expected)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"GRE-Net model tensor '{expected}' was not found at the expected position (got '{actual}').");
        }
    }

    private static int ResolveFrequencyBins(NodeMetadata metadata)
    {
        int[] dimensions = metadata.Dimensions;
        return dimensions.Length >= 2 && dimensions[1] > 0 ? dimensions[1] : ExpectedFrequencyBins;
    }

    private static long[] ResolveShape(NodeMetadata metadata, int frequencyBins)
    {
        int[] dimensions = metadata.Dimensions;
        if (dimensions.Length == 0 || dimensions.Any(dimension => dimension == 0 || dimension < -1))
        {
            throw new InvalidOperationException("GRE-Net cache tensor has an invalid shape.");
        }

        long[] shape = new long[dimensions.Length];
        for (int i = 0; i < dimensions.Length; i++)
        {
            shape[i] = dimensions[i] > 0 ? dimensions[i] : i == 1 ? frequencyBins : 1;
        }

        return shape;
    }

    private static void DisposeValues(OrtValue[][]? banks)
    {
        if (banks is null)
        {
            return;
        }

        foreach (OrtValue[]? bank in banks)
        {
            if (bank is null)
            {
                continue;
            }

            foreach (OrtValue? value in bank)
            {
                value?.Dispose();
            }
        }
    }

    private void DisposePartiallyInitialized()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        DisposeResources();
    }

    private void DisposeResources()
    {
        DisposeValues(_cacheValues);
        _complexOutputValue?.Dispose();
        _phaseOutputValue?.Dispose();
        _ampOutputValue?.Dispose();
        _phaseValue?.Dispose();
        _ampValue?.Dispose();
        _runOptions?.Dispose();
        _session?.Dispose();
        _sessionOptions?.Dispose();
    }
}
