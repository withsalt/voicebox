using System.Globalization;

namespace VoiceBox.Speaker.Streaming.Models;

/// <summary>Parsed and validated <c>config.ini</c> contract for the streaming speaker encoder.</summary>
internal sealed class StreamingSpeakerModelConfig
{
    public required string ModelId { get; init; }
    public required string Variant { get; init; }
    public required int SampleRate { get; init; }
    public required int FeatureDimension { get; init; }
    public required string WindowType { get; init; }
    public required int EmbeddingDimension { get; init; }
    public required int FrameEmbeddingDimension { get; init; }
    public required int CacheFloatCount { get; init; }
    public required int StepSamples { get; init; }
    public required int DefaultChunkSamples { get; init; }
    public required float AttentionUniformFloor { get; init; }
    public required float CmvnClamp { get; init; }
    public required float CmvnStdFloor { get; init; }
    public float DefaultThreshold { get; init; } = 0.50f;

    public static StreamingSpeakerModelConfig Load(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Streaming speaker config.ini not found: {path}", path);

        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string rawLine in File.ReadAllLines(path))
        {
            string line = rawLine.Trim();
            if (line.Length == 0 || line[0] is '#' or ';' or '[')
                continue;
            int eq = line.IndexOf('=');
            if (eq <= 0)
                continue;
            map[line[..eq].Trim()] = line[(eq + 1)..].Trim();
        }

        string modelId = RequireString(map, "model_id", path);
        string variant = RequireString(map, "variant", path);
        int sampleRate = RequireInt(map, "sample_rate", path);
        int fbankBins = RequireInt(map, "fbank_bins", path);
        string window = RequireString(map, "fbank_window", path);
        int embDim = RequireInt(map, "embedding_dim", path);
        int frameDim = RequireInt(map, "frame_dim", path);
        int cacheFloats = RequireInt(map, "cache_floats", path);
        int stepSamples = RequireInt(map, "step_samples", path);
        int chunkSamples = RequireInt(map, "default_chunk_samples", path);
        float attFloor = RequireFloat(map, "att_uniform_floor", path);
        float cmvnClamp = RequireFloat(map, "cmvn_clamp", path);
        float cmvnStdFloor = RequireFloat(map, "cmvn_std_floor", path);
        float threshold = 0.50f;
        if (map.TryGetValue("threshold", out string? thStr))
        {
            bool validTh = float.TryParse(thStr, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsedTh)
                && float.IsFinite(parsedTh)
                && parsedTh is >= -1f and <= 1f;
            if (!validTh)
                throw new InvalidDataException($"Invalid threshold '{thStr}' in '{path}'.");
            threshold = parsedTh;
        }

        if (sampleRate != 16000 || fbankBins != 80 || !string.Equals(window, "povey", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Unsupported streaming speaker frontend config in '{path}': sr={sampleRate}, bins={fbankBins}, window={window}.");
        if (embDim <= 0
            || frameDim <= 0
            || frameDim > int.MaxValue / 2
            || cacheFloats <= 0
            || stepSamples != 320
            || chunkSamples <= 0
            || chunkSamples % stepSamples != 0)
        {
            throw new InvalidDataException(
                $"Invalid geometry in '{path}': emb={embDim}, frame={frameDim}, cache={cacheFloats}, step={stepSamples}, chunk={chunkSamples}.");
        }
        if (!(attFloor is >= 0f and < 1f) || !(cmvnClamp > 0f) || !(cmvnStdFloor > 0f))
            throw new InvalidDataException($"Invalid streaming speaker numeric parameters in '{path}'.");

        return new StreamingSpeakerModelConfig
        {
            ModelId = modelId,
            Variant = variant,
            SampleRate = sampleRate,
            FeatureDimension = fbankBins,
            WindowType = window,
            EmbeddingDimension = embDim,
            FrameEmbeddingDimension = frameDim,
            CacheFloatCount = cacheFloats,
            StepSamples = stepSamples,
            DefaultChunkSamples = chunkSamples,
            AttentionUniformFloor = attFloor,
            CmvnClamp = cmvnClamp,
            CmvnStdFloor = cmvnStdFloor,
            DefaultThreshold = threshold,
        };
    }

    private static string RequireString(Dictionary<string, string> map, string key, string path)
    {
        if (!map.TryGetValue(key, out string? value) || string.IsNullOrWhiteSpace(value))
            throw new InvalidDataException($"Missing required key '{key}' in '{path}'.");
        return value;
    }

    private static int RequireInt(Dictionary<string, string> map, string key, string path)
    {
        string raw = RequireString(map, key, path);
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
            throw new InvalidDataException($"Invalid integer for '{key}'='{raw}' in '{path}'.");
        return value;
    }

    private static float RequireFloat(Dictionary<string, string> map, string key, string path)
    {
        string raw = RequireString(map, key, path);
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || !float.IsFinite(value))
            throw new InvalidDataException($"Invalid float for '{key}'='{raw}' in '{path}'.");
        return value;
    }
}
