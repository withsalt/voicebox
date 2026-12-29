# VoiceBox.Speaker.Streaming

面向实时语音交互的真因果流式说话人验证组件（`IStreamSpeakerService` / `ISpeakerService`），为 `VoiceBox.Assistant` 在线声纹认证（唤醒、单讲与播放期双讲打断）默认推荐提供方。

## 核心特性

- **真因果流式推理**：单动态 ONNX 图（`stream_sv_encoder.onnx`，`F_L_12M`）在显式扁平 FIR 因果缓存（`90,960` floats）上执行 80 ms / 120 ms 分块推理，每步输出 20 ms 粒度的帧嵌入 `h`（512 维）、正注意力权重 `w`（512 维）与解耦质量门 `q_prob`；支持零堆分配的 `OrtIoBinding` 热路径与播放期双流 `batch=2` 联合推理。
- **离线与流式同图一致**：通过同一个动态因果编码器与 SIMD 加速的 `LayerNorm + Linear + L2Norm` 投影头（`stream_sv_head.bin`），在线分块流式结果与零状态整句注册提取完全对齐（256 维 L2 归一化嵌入）。
- **内置 AS-Norm 背景库**：随包附带 2,500 名未见说话人的 FP16 背景库（`cohort.bin`），与模型组合 SHA-256 摘要（`ModelDigest`）强绑定；`VoiceBox.Assistant` 开启声纹确认时自动采用 AS-Norm Z-score 裁决（默认常规阈值 `3.00`，高置信早停阈值 `3.80`），并自动联动 `VoiceBox.DTD.RenderAware` 的目标说话人条件双讲模型。

## 模型契约

- 输入音频：16 kHz、单声道、`Float32`（`[-1, 1]`）
- 前端特征：无状态 80 维 Kaldi Povey FBank（25 ms 窗长 / 10 ms 帧移，无帧间可变状态，支持设备残差锚点 CMVN）
- 输出维度：帧级 `h/w` 为 512 维（20 ms 步长），句级嵌入为 256 维单位向量
- 打包产物：`runtimes/models/speaker/streaming/` 下的 `stream_sv_encoder.onnx`、`stream_sv_head.bin`、`config.ini` 与 `cohort.bin`（详见 [MODEL.md](runtimes/models/speaker/streaming/MODEL.md)）

## 注册与使用

### 1. 通过 `AudioServiceManager` / DI 注册（配合 `VoiceBox.Assistant`）

```csharp
using VoiceBox.Core;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Speaker.Streaming;

IAudioServiceManager manager = new AudioServiceManager()
    .AddStreamingSpeakerService(o =>
    {
        o.SampleRate = 16000;
        o.ChannelCount = 1;
        o.SampleFormat = SampleFormat.Float32;
        o.ExecutionProvider = OnnxExecutionProvider.Cpu; // 或 OnnxExecutionProvider.Cuda
    })
    .Build();
```

在 `VoiceBox.Assistant` 中，将解析到的 `IStreamSpeakerService` 传入 `.AddSpeakerVerification(speaker)` 并设置 `options.Speaker.Confirmation.Enable = true` 即可启用在线本人确认（若同时注册 `AddBargeIn(...)`，会自动开启说话人条件 DTD，无需额外开关）。

### 2. 独立调用

```csharp
using Microsoft.Extensions.Options;
using VoiceBox.Speaker.Streaming;
using VoiceBox.Speaker.Streaming.Models;

using var speaker = new StreamingSpeakerService(
    Options.Create(new StreamingSpeakerOptions
    {
        ChunkMs = 80,
        PlaybackChunkMs = 80,
        ThreadsNum = 2,
    }));

speaker.Enroll("owner", enrollmentAudio);
float cosine = speaker.Verify(enrollmentAudio, trialAudio);
```

## 运行时依赖

组件仅引用 `Microsoft.ML.OnnxRuntime.Managed`。消费端可执行程序需按目标推理后端提供匹配的原生 ONNX Runtime 包（如 `Microsoft.ML.OnnxRuntime`、`Microsoft.ML.OnnxRuntime.Gpu` 或 `Microsoft.ML.OnnxRuntime.DirectML`）。
