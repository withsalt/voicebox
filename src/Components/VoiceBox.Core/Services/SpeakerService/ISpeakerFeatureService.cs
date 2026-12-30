namespace VoiceBox.Core.Services.SpeakerService
{
    /// <summary>
    /// 可选的帧级特征扩展接口：允许调用方按 10ms 帧增量缓存原始 FBank 特征、在特征空间完成静音/回声帧过滤
    /// （消除波形硬拼接伪影），并在短语音推理时注入长时信道均值执行先验收缩 CMN（Shrinkage CMN），
    /// 避免短语气词（200~500ms）上逐段 CMN 抹除说话人声道基线。
    /// </summary>
    public interface ISpeakerFeatureService : ISpeakerService
    {
        /// <summary>每帧特征维度（如 80 维 Kaldi log-mel FBank）。</summary>
        int FeatureDimension { get; }

        /// <summary>单帧分析窗样本数（如 16kHz 下 25ms = 400 样本）。</summary>
        int FrameLengthSamples { get; }

        /// <summary>相邻帧移样本数（如 16kHz 下 10ms = 160 样本）。</summary>
        int FrameShiftSamples { get; }

        /// <summary>
        /// 计算连续音频段对应的未做 CMN 的原始行优先 FBank 特征 [<paramref name="frameCount"/>, FeatureDimension]。
        /// </summary>
        void ComputeRawFrameFeatures(ReadOnlySpan<float> samples, Span<float> destination, out int frameCount);

        /// <summary>
        /// 直接从原始 FBank 特征提取 L2 归一化 embedding。
        /// 当 <paramref name="channelMeanReference"/> 非空且 <paramref name="cmnShrinkageReferenceFrames"/> &gt; 0 时，
        /// 使用 <c>mu_eff = alpha * mu_seg + (1 - alpha) * mu_channel</c>（<c>alpha = N / (N + tau)</c>）
        /// 执行先验收缩 CMN，缓解超短语音（&lt; 1s）逐段减均值导致的音色损失。
        /// </summary>
        float[] ExtractEmbeddingFromFeatures(
            ReadOnlySpan<float> rawFbankFrames,
            int frameCount,
            ReadOnlySpan<float> channelMeanReference = default,
            float cmnShrinkageReferenceFrames = 0f);
    }
}
