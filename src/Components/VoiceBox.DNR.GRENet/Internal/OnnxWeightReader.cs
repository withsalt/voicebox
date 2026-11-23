using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Minimal zero-dependency ONNX protobuf reader that extracts graph topology and FP32 weight
/// initializers directly from a static GRE-Net ONNX model. Returns null for malformed or
/// unsupported files so callers can fall back to ONNX Runtime cleanly.
/// </summary>
internal static class OnnxWeightReader
{
    internal readonly record struct OnnxNodeInfo(string OpType, List<string> Inputs);

    internal sealed class OnnxFloatTensor(long[] dims, float[] data)
    {
        public long[] Dims { get; } = dims;

        public float[] Data { get; } = data;
    }

    internal sealed class OnnxGraphData
    {
        public List<string> InputNames { get; } = [];

        public List<string> OutputNames { get; } = [];

        public List<OnnxNodeInfo> Nodes { get; } = [];

        public Dictionary<string, OnnxFloatTensor> FloatTensors { get; } = new(StringComparer.Ordinal);
    }

    public static OnnxGraphData? TryRead(string modelPath)
    {
        byte[] bytes = File.ReadAllBytes(modelPath);
        ReadOnlySpan<byte> span = bytes;
        int pos = 0;
        while (pos < span.Length)
        {
            if (!TryReadTag(span, ref pos, out int fieldNumber, out int wireType))
            {
                return null;
            }

            if (fieldNumber == 7 && wireType == 2)
            {
                if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> graphSpan))
                {
                    return null;
                }

                return TryReadGraph(graphSpan);
            }

            if (!TrySkipField(span, ref pos, wireType))
            {
                return null;
            }
        }

        return null;
    }

    private static OnnxGraphData? TryReadGraph(ReadOnlySpan<byte> span)
    {
        var graph = new OnnxGraphData();
        int pos = 0;
        while (pos < span.Length)
        {
            if (!TryReadTag(span, ref pos, out int fieldNumber, out int wireType))
            {
                return null;
            }

            if (wireType == 2 && fieldNumber is 1 or 5 or 11 or 12)
            {
                if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> sub))
                {
                    return null;
                }

                switch (fieldNumber)
                {
                    case 1:
                        if (!TryReadNode(sub, out OnnxNodeInfo node))
                        {
                            return null;
                        }

                        graph.Nodes.Add(node);
                        break;
                    case 5:
                        if (!TryReadTensor(sub, out string? tensorName, out OnnxFloatTensor? tensor))
                        {
                            return null;
                        }

                        if (tensorName is not null && tensor is not null)
                        {
                            graph.FloatTensors[tensorName] = tensor;
                        }

                        break;
                    case 11:
                        if (!TryReadValueInfoName(sub, out string inputName))
                        {
                            return null;
                        }

                        graph.InputNames.Add(inputName);
                        break;
                    case 12:
                        if (!TryReadValueInfoName(sub, out string outputName))
                        {
                            return null;
                        }

                        graph.OutputNames.Add(outputName);
                        break;
                }

                continue;
            }

            if (!TrySkipField(span, ref pos, wireType))
            {
                return null;
            }
        }

        return graph;
    }

    private static bool TryReadValueInfoName(ReadOnlySpan<byte> span, out string name)
    {
        name = string.Empty;
        int pos = 0;
        while (pos < span.Length)
        {
            if (!TryReadTag(span, ref pos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            if (fieldNumber == 1 && wireType == 2)
            {
                if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> nameBytes))
                {
                    return false;
                }

                name = Encoding.UTF8.GetString(nameBytes);
                continue;
            }

            if (!TrySkipField(span, ref pos, wireType))
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryReadNode(ReadOnlySpan<byte> span, out OnnxNodeInfo node)
    {
        string opType = string.Empty;
        List<string> inputs = [];
        int pos = 0;
        while (pos < span.Length)
        {
            if (!TryReadTag(span, ref pos, out int fieldNumber, out int wireType))
            {
                node = default;
                return false;
            }

            if (wireType == 2 && fieldNumber is 1 or 4)
            {
                if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> strBytes))
                {
                    node = default;
                    return false;
                }

                string value = Encoding.UTF8.GetString(strBytes);
                if (fieldNumber == 1)
                {
                    inputs.Add(value);
                }
                else
                {
                    opType = value;
                }

                continue;
            }

            if (!TrySkipField(span, ref pos, wireType))
            {
                node = default;
                return false;
            }
        }

        node = new OnnxNodeInfo(opType, inputs);
        return true;
    }

    private static bool TryReadTensor(ReadOnlySpan<byte> span, out string? name, out OnnxFloatTensor? tensor)
    {
        name = null;
        tensor = null;
        List<long> dims = [];
        int dataType = 0;
        List<float>? floatData = null;
        int rawOffset = -1;
        int rawLength = 0;

        int pos = 0;
        while (pos < span.Length)
        {
            if (!TryReadTag(span, ref pos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            switch (fieldNumber)
            {
                case 1 when wireType == 0:
                    if (!TryReadVarint(span, ref pos, out ulong dimVal))
                    {
                        return false;
                    }

                    dims.Add((long)dimVal);
                    break;
                case 1 when wireType == 2:
                    if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> packedDims))
                    {
                        return false;
                    }

                    int dp = 0;
                    while (dp < packedDims.Length)
                    {
                        if (!TryReadVarint(packedDims, ref dp, out ulong dimValPacked))
                        {
                            return false;
                        }

                        dims.Add((long)dimValPacked);
                    }

                    break;
                case 2 when wireType == 0:
                    if (!TryReadVarint(span, ref pos, out ulong dt))
                    {
                        return false;
                    }

                    dataType = (int)dt;
                    break;
                case 4 when wireType == 5:
                    if (pos + 4 > span.Length)
                    {
                        return false;
                    }

                    floatData ??= [];
                    floatData.Add(BinaryPrimitives.ReadSingleLittleEndian(span.Slice(pos, 4)));
                    pos += 4;
                    break;
                case 4 when wireType == 2:
                    if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> packedFloats) || (packedFloats.Length & 3) != 0)
                    {
                        return false;
                    }

                    floatData ??= new List<float>(packedFloats.Length / 4);
                    for (int i = 0; i < packedFloats.Length; i += 4)
                    {
                        floatData.Add(BinaryPrimitives.ReadSingleLittleEndian(packedFloats.Slice(i, 4)));
                    }

                    break;
                case 8 when wireType == 2:
                    if (!TryReadLengthDelimited(span, ref pos, out ReadOnlySpan<byte> nameBytes))
                    {
                        return false;
                    }

                    name = Encoding.UTF8.GetString(nameBytes);
                    break;
                case 9 when wireType == 2:
                    if (!TryReadVarint(span, ref pos, out ulong rawLenU) || rawLenU > (ulong)(span.Length - pos))
                    {
                        return false;
                    }

                    rawOffset = pos;
                    rawLength = (int)rawLenU;
                    pos += rawLength;
                    break;
                default:
                    if (!TrySkipField(span, ref pos, wireType))
                    {
                        return false;
                    }

                    break;
            }
        }

        if (dataType != 1 || string.IsNullOrEmpty(name))
        {
            return true;
        }

        long expectedElements = 1;
        for (int i = 0; i < dims.Count; i++)
        {
            long dim = dims[i];
            if (dim < 0 || (dim > 0 && expectedElements > (int.MaxValue / sizeof(float)) / dim))
            {
                return false;
            }

            expectedElements *= dim;
        }

        float[] values;
        if (rawOffset >= 0)
        {
            if (rawLength != expectedElements * sizeof(float))
            {
                return false;
            }

            values = new float[expectedElements];
            if (BitConverter.IsLittleEndian)
            {
                span.Slice(rawOffset, rawLength).CopyTo(MemoryMarshal.AsBytes(values.AsSpan()));
            }
            else
            {
                ReadOnlySpan<byte> raw = span.Slice(rawOffset, rawLength);
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.Slice(i * 4, 4));
                }
            }
        }
        else if (floatData is not null)
        {
            if (floatData.Count != expectedElements)
            {
                return false;
            }

            values = floatData.ToArray();
        }
        else
        {
            return false;
        }

        tensor = new OnnxFloatTensor(dims.ToArray(), values);
        return true;
    }

    private static bool TryReadTag(ReadOnlySpan<byte> span, ref int pos, out int fieldNumber, out int wireType)
    {
        if (!TryReadVarint(span, ref pos, out ulong tag))
        {
            fieldNumber = 0;
            wireType = 0;
            return false;
        }

        fieldNumber = (int)(tag >> 3);
        wireType = (int)(tag & 7);
        return fieldNumber > 0;
    }

    private static bool TryReadVarint(ReadOnlySpan<byte> span, ref int pos, out ulong value)
    {
        value = 0;
        int shift = 0;
        while (pos < span.Length && shift < 64)
        {
            byte b = span[pos++];
            value |= (ulong)(b & 0x7F) << shift;
            if ((b & 0x80) == 0)
            {
                return true;
            }

            shift += 7;
        }

        return false;
    }

    private static bool TryReadLengthDelimited(ReadOnlySpan<byte> span, ref int pos, out ReadOnlySpan<byte> slice)
    {
        if (!TryReadVarint(span, ref pos, out ulong len) || len > (ulong)(span.Length - pos))
        {
            slice = default;
            return false;
        }

        slice = span.Slice(pos, (int)len);
        pos += (int)len;
        return true;
    }

    private static bool TrySkipField(ReadOnlySpan<byte> span, ref int pos, int wireType)
    {
        switch (wireType)
        {
            case 0:
                return TryReadVarint(span, ref pos, out _);
            case 1:
                if (pos + 8 > span.Length)
                {
                    return false;
                }

                pos += 8;
                return true;
            case 2:
                return TryReadLengthDelimited(span, ref pos, out _);
            case 5:
                if (pos + 4 > span.Length)
                {
                    return false;
                }

                pos += 4;
                return true;
            default:
                return false;
        }
    }
}
