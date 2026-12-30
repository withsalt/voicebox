# VoiceBox

[![.NET](https://img.shields.io/badge/.NET-10.0-512BD4)](https://dotnet.microsoft.com/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

[简体中文](README.md) | **English**

## Introduction

VoiceBox is a modular voice interaction framework built with **.NET**, **covering nearly the entire pipeline from microphone capture to spoken response playback**. Components can be used independently or assembled as needed. With `VoiceBox.Assistant`, you can build anything from a minimal question-and-answer loop to a powerful voice assistant that supports natural, multi-turn conversations.

- **Comprehensive components**: Audio recording and playback, high-pass filtering, echo cancellation, noise reduction, voice activity detection, wake word detection, double-talk detection, speaker verification, ASR, LLM, and TTS.
- **Flexible composition**: `VoiceBox.Assistant` orchestrates the components. Start with a simple question-and-answer pipeline, then add wake word detection, continuous conversation, owner verification, voice interruption, and tool calling to build a personal voice assistant you can talk to at any time. Supports fluent registration through `AudioServiceManager` and .NET dependency injection.
- **Local or online operation**: Build a fully offline voice assistant with local models, or connect to online speech services (currently Volcengine Doubao, with support for extending to other providers) and OpenAI-compatible LLM services.
- **Streaming processing**: Real-time audio processing, streaming ASR, streaming LLM text output, and streaming TTS audio output.
- **Tool integration**: Assistants can call in-process tools and MCP services for voice queries and integration with business systems.

## Support Us

If you would like a custom wake word for your voice assistant, you can support the project's ongoing maintenance and development by ordering the **custom wake word training service**.

- **Try it online**: [Explore the wake word demo](https://kws.pub.quarkbook.com/) before you decide.
- **Training fee**: **CNY 300 per training session**.
- **Place an order**: [Wake word training service on Xianyu](https://m.tb.cn/h.j2Os9hw?tk=3LcHTEIx4nR).

The training code is also **fully open source**: [voicebox-kws-train-opensource](https://github.com/withsalt/voicebox-kws-train-opensource). You can train your own models or have me help with training. Thank you for supporting open source in your own way!

## Model Downloads

All models required by the project are available at **[ModelScope · withsalt/voicebox_models](https://www.modelscope.cn/models/withsalt/voicebox_models)**.

The full model repository is large, so download only the models needed by your selected modules. This code repository already includes some small models (such as VAD and DNR models) and native libraries. Prepare ASR, TTS, LLM, and other models according to the demo configuration. Model paths are typically specified through module options such as `ModelPath` and `ModelDirectory`.

To export models yourself, see the instructions in the corresponding directories under [scripts](scripts).

## Modules

Assistant and conversation projects are under `src/Assistant`; other components are under `src/Components`. Reference the ones you need. Each group has its own `Test` and `Demos` subdirectories. Third-party projects remain under `src/Thirdparty`.

Solution entry points: [all projects](src/VoiceBox.All.slnx), [assistant](src/Assistant/VoiceBox.Assistant.slnx), and [components](src/Components/VoiceBox.Components.slnx). Run `dotnet build src/VoiceBox.All.slnx` from the repository root to build all projects.

| Category | Name | Description |
| --- | --- | --- |
| Core | `VoiceBox.Core` | Shared service interfaces and service management |
| Audio processing | `VoiceBox.Audio.Common` | PCM, WAV, and Opus reading, plus streaming resampling |
| Audio backend | `VoiceBox.Audio.PortAudio` | PortAudio-based recording, playback, and full-duplex components |
| Audio backend | `VoiceBox.Audio.MiniAudio` | miniaudio-based recording, playback, and full-duplex components |
| HPF (high-pass filtering) | `VoiceBox.Hpf.Butterworth` | Butterworth high-pass filter for suppressing DC and low-frequency noise |
| APM (audio preprocessing) | `VoiceBox.Apm.WebRtc` | WebRTC-based HPF, AEC3 (with neural network support), noise suppression, AGC2, and acoustic delay estimation |
| AEC (echo cancellation) | `VoiceBox.Aec.Dfsmn` | Linear echo cancellation and DFSMN neural residual echo suppression |
| AEC (echo cancellation) | `VoiceBox.Aec.Dtln` | DTLN-aec two-stage streaming echo cancellation |
| DNR (noise reduction) | [VoiceBox.Dnr.RNNoise](src/Components/VoiceBox.Dnr.RNNoise/README.md) | RNNoise real-time noise reduction with built-in sample rate conversion |
| DNR (noise reduction) | [VoiceBox.Dnr.DeepFilterNet](src/Components/VoiceBox.Dnr.DeepFilterNet/README.md) | DeepFilterNet3 low-latency streaming noise reduction |
| DNR (noise reduction) | [VoiceBox.Dnr.DPDFNet](src/Components/VoiceBox.Dnr.DPDFNet/README.md) | DPDFNet streaming noise reduction with multiple model sizes |
| DNR (noise reduction) | [VoiceBox.Dnr.Hush](src/Components/VoiceBox.Dnr.Hush/README.md) | Hush / DeepFilterNet3-SE streaming noise reduction at 16 kHz |
| DNR (dereverberation) | [VoiceBox.Dnr.GRENet](src/Components/VoiceBox.Dnr.GRENet/README.md) | GRE-Net streaming room reverberation suppression |
| DTD (double-talk detection) | [VoiceBox.Dtd.RenderAware](src/Components/VoiceBox.Dtd.RenderAware/README.md) | Detects user speech during playback using microphone and playback reference signals; includes both general and speaker-conditioned models trained for `VoiceBox.Assistant` |
| VAD (voice activity detection) | `VoiceBox.Vad.FireRed` | FireRed VAD with speech start/end events and speech probabilities |
| VAD (voice activity detection) | `VoiceBox.Vad.Silero` | Silero VAD for detecting speech segments and silence boundaries |
| KWS (keyword spotting) | `VoiceBox.Wakeup.FsmnKws` | FSMN + CTC streaming wake word detection; reads keywords from model metadata; the recommended backend for voice wake-up |
| KWS (keyword spotting) | `VoiceBox.Wakeup.SherpaOnnxKws` | Keyword spotting with sherpa-onnx Zipformer-Transducer models |
| KWS (keyword spotting) | `VoiceBox.Wakeup.OpenWakeWord` | Loads openWakeWord ONNX wake word models, with shared feature extraction across multiple models |
| ASR (speech recognition) | `VoiceBox.Asr.Qwen3` | Local streaming recognition with Qwen3-ASR |
| ASR (speech recognition) | `VoiceBox.Asr.Confucius4` | Local streaming recognition with Confucius4-R2T2 |
| ASR (speech recognition) | `VoiceBox.Asr.FireRedAsr2` | Local recognition with FireRedASR2; streaming recognition is not supported |
| ASR (speech recognition) | `VoiceBox.Asr.DoubaoOnline` | Online streaming recognition through Volcengine Doubao speech services |
| Speaker verification | [VoiceBox.Speaker.Streaming](src/Components/VoiceBox.Speaker.Streaming/README.md) | True causal streaming 256-dim speaker verification (`IStreamingSpeakerService`) with built-in AS-Norm cohort and dual-stream inference; default recommended provider for `VoiceBox.Assistant` |
| Speaker verification | `VoiceBox.Speaker.CampPlus` | CAM++ speaker embedding extraction, enrollment, comparison, and sliding-window detection |
| Speaker verification | [VoiceBox.Speaker.WeSpeaker](src/Components/VoiceBox.Speaker.WeSpeaker/README.md) | WeSpeaker CN-Celeb ResNet34 speaker embedding extraction and verification |
| LLM (language model) | `VoiceBox.Llm.OpenAI` | OpenAI-compatible API with streaming text and structured tool calling |
| LLM (language model) | `VoiceBox.Llm.LLamaSharp` | Local GGUF model inference through LLamaSharp / llama.cpp, with grammar-constrained structured tool calling |
| TTS (speech synthesis) | `VoiceBox.Tts.Qwen3` | Qwen3-TTS CustomVoice with preset voices and streaming synthesis |
| TTS (speech synthesis) | `VoiceBox.Tts.VoxCPM` | VoxCPM streaming synthesis with voice cloning from reference audio and text |
| TTS (speech synthesis) | [VoiceBox.Tts.Hojo](src/Components/VoiceBox.Tts.Hojo/README.md) | Hojo 80M / 40M V2 original and INT8 models, fixed voices with native C# CPU audio streaming |
| TTS (speech synthesis) | `VoiceBox.Tts.DoubaoOnline` | Online streaming speech synthesis through Volcengine Doubao speech services |
| Assistant | `VoiceBox.Assistant` | Composable orchestration for minimal question-and-answer or multi-turn voice assistants, with wake word detection, speaker verification, and playback interruption |
| Conversation | `VoiceBox.Assistant.Conversation.Abstractions` | Business conversation contract; BCL-only so callers can own their dialogue logic |
| Conversation | `VoiceBox.Assistant.Conversation` | Default LLM conversation with bounded history, context providers, and a tool runtime |
| Conversation | `VoiceBox.Assistant.Conversation.Mcp` | MCP tool source: stdio, Streamable HTTP, and MCP Tasks |

## VoiceBox.Assistant (Voice Assistant)

`VoiceBox.Assistant` is a composable voice assistant component that orchestrates voice interaction, the playback queue, cancellation, and lifecycle. Dialogue understanding, answer generation, and conversation history belong to the `IConversationSession` supplied by the caller.

There are two independent integration paths: reference only `VoiceBox.Assistant.Conversation.Abstractions` and implement your own `IConversationSession`, local tools, and tool sources; or use the optional `VoiceBox.Assistant.Conversation` default implementation and compose context, local tools, and MCP tool sources as needed. The same components support two configurations:

- **Minimal question-and-answer loop**: Connect only recording, playback, VAD, ASR, LLM, and TTS to let the user speak and receive a spoken response.
- **Natural multi-turn conversation**: Add wake word detection, speaker verification, voice interruption, and tool-enabled conversations as needed. Conversation history and continuous conversation allow follow-up questions, and users can interrupt while a response is playing.

Model configuration:

All models required by the assistant demo can be downloaded from the model repository. Model paths are configured centrally in [AudioDefaults.cs](src/Assistant/Demos/VoiceAssistantDemo/AudioDefaults.cs). Set `BASE_MODEL_DIR` to the directory that directly contains `kws`, `asr`, and `tts` (such as `v1` under your download directory), and verify that the models exist at the configured subpaths.

Basic question-and-answer pipeline:

```text
Microphone → VAD utterance segmentation → ASR → LLM → TTS → Speaker
```

Echo cancellation, noise reduction, and high-pass filtering can be added to the capture pipeline as needed. Audio can use a single full-duplex service or separate recording and playback services. The LLM and TTS use streaming interfaces. **The assistant currently obtains the complete ASR result at the end of each utterance before calling the LLM; response text is synthesized and played in segments.**

Register optional capabilities through the builder:

| Capability | Registration | Behavior and requirements |
| --- | --- | --- |
| Wake word detection and continuous conversation | `AddWakeup(wakeup)` | Starts a conversation after wake-up; supports multiple consecutive turns and returns to waiting for a wake word after an idle timeout or an end phrase |
| Speaker verification | `AddSpeakerVerification(speaker)` | Enables multi-user online speaker verification (requires `IStreamingSpeakerService`, e.g., `VoiceBox.Speaker.Streaming`); speaker enrollment is required on first use; automatically enables speaker-conditioned DTD when barge-in is also active |
| Interruption during playback | `AddBargeIn(delayEstimatorFactory)` | Can stop the current response when the user starts speaking; requires simultaneous capture and playback, a playback reference, and a processed capture timeline |
| Business conversation | `UseConversation(session)` | The assistant consumes one uniform output stream; the session may be fully custom or the default LLM conversation extended with context, local tools, or MCP |

Assemble a minimal question-and-answer assistant using existing service instances:

```csharp
using VoiceBox.Assistant;
using VoiceBox.Assistant.Conversation;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.LlmService;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.VadService;

static async Task RunAssistantAsync(
    IAudioDuplexService audio,
    IVoiceActivityDetectionService vad,
    IStreamingAsrService asr,
    IStreamingLlmService llm,
    IStreamingTtsService tts)
{
    await using IConversationSession conversation = new ConversationBuilder(llm)
        .UseOptions(options => options.SystemPrompt = "Answer concisely in English.")
        .Build();

    using var assistant = VoiceAssistant.CreateBuilder()
        .UseAudio(audio)
        .UseVad(vad)
        .UseAsr(asr)
        .UseTts(tts)
        .UseConversation(conversation)
        .Build();

    assistant.UserSpoke += (_, e) => Console.WriteLine($"User: {e.Text}");
    assistant.ResponseTextDelta += (_, e) =>
    {
        if (!e.IsThinking) Console.Write(e.Text);
    };

    await assistant.StartAsync();
    Console.ReadLine();
    await assistant.StopAsync();
}
```

See [VoiceAssistantDemo](src/Assistant/Demos/VoiceAssistantDemo) for service creation and configuration. Assemble the runtime explicitly through `VoiceAssistant.CreateBuilder()` and drive `StartAsync` / `StopAsync` / `Dispose` from your host. See the [assistant architecture document](docs/voicebox-assistant-architecture.md) for the detailed design.

## Requirements

| Item | Requirement |
| --- | --- |
| Development environment | .NET 10 SDK; builds from the command line without a specific IDE |
| Operating system | Platform support depends on the selected backend; the repository includes some native dependencies for Windows x64 and Linux x64 / ARM64 |
| Audio devices | Real-time demos require a working microphone, speakers, and the corresponding device permissions |
| Local models | Prepare the models required by your selected modules; RAM, VRAM, and real-time performance depend on model size, precision, and hardware |
| Online services | Configure the corresponding API keys and model or resource IDs, and ensure network connectivity |
| Python / C++ | Required only when exporting models or building native dependencies yourself; follow the relevant script instructions |

Most ONNX modules reference only `Microsoft.ML.OnnxRuntime.Managed`. **Applications running these modules must also provide a native runtime**, with a version matching the Managed package:

| Inference backend | NuGet package required by the application | Additional requirements |
| --- | --- | --- |
| CPU | `Microsoft.ML.OnnxRuntime` | The model and its operators must support CPU execution |
| NVIDIA CUDA | `Microsoft.ML.OnnxRuntime.Gpu` | Compatible NVIDIA drivers, CUDA, and cuDNN |
| DirectML | `Microsoft.ML.OnnxRuntime.DirectML` | Windows and a compatible GPU driver |

The `ExecutionProvider` configuration must match the runtime. LLamaSharp also requires a `LLamaSharp.Backend.*` package. The demo `.csproj` files include examples of backend references.

## Quick Start

### 1. Get the source

```powershell
git clone https://github.com/withsalt/voicebox.git
cd voicebox
```

### 2. Run the recording demo first

This demo requires no models or API keys and helps check your microphone and audio environment. Run it from the repository root:

```powershell
dotnet run --project src/Components/Demos/AudioRecordDemo -c Release -- recording.wav
```

The program lists input devices and uses the default microphone. Press Enter or Ctrl+C to stop and save a **16 kHz, mono, PCM16 WAV** file. To select a device, append its input device index after the filename.

### 3. Run the voice assistant

The current [Program.cs](src/Assistant/Demos/VoiceAssistantDemo/Program.cs) selects **Plan04**: miniaudio + WebRTC APM + GRE-Net DNR + FireRed VAD + FSMN KWS + VoiceBox.Speaker.Streaming, with **Confucius4 (CUDA) recognition, an online LLM, and VoxCPM (CPU) synthesis**. Owner verification, continuous conversation, voice interruption, and date/weather tools are enabled.

Before running:

1. Download the models listed above and update `BASE_MODEL_DIR` and the model paths in [AudioDefaults.cs](src/Assistant/Demos/VoiceAssistantDemo/AudioDefaults.cs).
2. Set the environment variables `OPENAI_API_KEY`, `OPENAI_BASE_URL` (the endpoint's base URL, without `/chat/completions`), and `OPENAI_MODEL` (the model name). `AudioDefaults` reads these values by default; only Plan02/Plan04, which use an online LLM, validate that they are provided. The API key and model must match the endpoint. Local configurations do not require these variables.
3. Prepare your CUDA/cuDNN environment. To change the ASR, TTS, or audio backend, update the service registrations in [Plan04](src/Assistant/Demos/VoiceAssistantDemo/Plan04_MIX_8GVRAM_ASR_GPU_TTS_CPU_LLM_ONLINE.cs) and the project's runtime references.

Run the following PowerShell commands from the repository root. **Enter the demo directory first** so that the relative paths to the `./voices/*.wav` voice reference files resolve correctly:

```powershell
$env:OPENAI_API_KEY = "your service API key"
$env:OPENAI_BASE_URL = "https://api.deepseek.com"
$env:OPENAI_MODEL = "deepseek-flash"
cd src/Assistant/Demos/VoiceAssistantDemo
dotnet run -c Release
```

On first launch, follow the prompts to enroll one or more speaker users. Then say “**小云小云**” (Mandarin: “Xiaoyun Xiaoyun”) to wake the assistant. Press Q or Esc to exit. If you replace the FSMN model, its `kws_meta.json` determines the actual wake phrase. Changing `WakeupWord` alone only changes the demo prompt and the assistant's name.

The multi-user speaker registry is saved under `tmp/speakers/` (`registry.json` and `profiles/{userId}.speaker.v4.json`), and per-user conversation snapshots are saved under `tmp/conversations/`. By default, the demo saves audio sent to ASR in `tmp/asr-audio/`. Set `$env:VOICEBOX_ASR_AUDIO_DIR = "off"` before starting to disable this.

The demo also provides the following configurations. Switch between them using `Plan*.Buid(...)` in `Program.cs`:

| Configuration | ASR | LLM | TTS | Notes |
| --- | --- | --- | --- | --- |
| [Plan01: Local CPU](src/Assistant/Demos/VoiceAssistantDemo/Plan01_CPU_8GRAM_ALL_LOCAL.cs) | FireRedASR2 | LLamaSharp | Hojo | Fully local CPU inference designed for 8 GB RAM machines |
| [Plan02: Online services](src/Assistant/Demos/VoiceAssistantDemo/Plan02_CPU_ALL_ONLINE.cs) | Doubao online | OpenAI-compatible service | Doubao online | Recommended for less powerful devices; Volcengine's generous free quotas can make personal usage nearly free |
| [Plan03: Local GPU](src/Assistant/Demos/VoiceAssistantDemo/Plan03_GPU_16GVRAM_ALL_LOCAL.cs) | Confucius4 | LLamaSharp | VoxCPM | Fully local GPU inference (CUDA); requires at least 16 GB of VRAM and provides a very good user experience |
| [Plan04: Hybrid local and online (default)](src/Assistant/Demos/VoiceAssistantDemo/Plan04_MIX_8GVRAM_ASR_GPU_TTS_CPU_LLM_ONLINE.cs) | Confucius4 / CUDA | OpenAI-compatible service | VoxCPM / CPU | GPU inference for ASR and CPU inference for TTS; requires at least 8 GB of VRAM and also provides a good user experience |

`VoiceBox.Llm.LLamaSharp` supports structured tool calling through llama.cpp grammars and requires a GGUF model and the appropriate native inference package. Plan01 uses `AudioDefaults.LlmGgufModelPath` with `GpuLayerCount = 0` for CPU inference.

For local LLM inference, the recommended approach is to serve a model with ollama or llama.cpp and connect to it through `VoiceBox.Llm.OpenAI`.

Plan02 requires the three `OPENAI_*` environment variables above, plus `VOLC_ASR_API_KEY` and `VOLC_TTS_API_KEY`. Audio preprocessing, VAD, wake word detection, and speaker verification still run locally. The VRAM sizes in the configuration filenames are labels for those configurations; measure actual usage with your selected models.

`ConversationTextDemo` uses the same three `OPENAI_*` environment variables for an online model; when `OPENAI_API_KEY` is not set, it uses an in-process echo model. In online mode, neither demo provides defaults for `OPENAI_BASE_URL` or `OPENAI_MODEL`; missing or whitespace-only values cause an error.

## Demos

Examples are located in [src/Assistant/Demos](src/Assistant/Demos) and [src/Components/Demos](src/Components/Demos). In addition to the recording and assistant demos above, choose a module demo from the table below. Model paths, devices, and execution backends are configured in each demo's source code.

| Category | Examples | Description |
| --- | --- | --- |
| Audio | [AudioPlayDemo](src/Components/Demos/AudioPlayDemo), [AudioRecordDemo](src/Components/Demos/AudioRecordDemo) | Play WAV / PCM / Opus samples included in the repository, or record microphone audio |
| Echo cancellation and preprocessing | [WebRtcApmLiveDemo](src/Components/Demos/WebRtcApmLiveDemo), [DtlnAecDemo](src/Components/Demos/DtlnAecDemo) | Real-time APM processing and DTLN echo cancellation |
| Noise reduction | [DeepFilterNetLiveDemo](src/Components/Demos/DeepFilterNetLiveDemo), [DPDFNetLiveDemo](src/Components/Demos/DPDFNetLiveDemo), [HushDnrLiveDemo](src/Components/Demos/HushDnrLiveDemo) | Real-time microphone noise reduction |
| Wake word detection | [FsmnKwsDemo](src/Components/Demos/FsmnKwsDemo), [SherpaOnnxKwsDemo](src/Components/Demos/SherpaOnnxKwsDemo), [WakeWordDemo](src/Components/Demos/WakeWordDemo) | Real-time detection with three wake word backends |
| Speech recognition | [Qwen3AsrDemo](src/Components/Demos/Qwen3AsrDemo), [Confucius4AsrDemo](src/Components/Demos/Confucius4AsrDemo), [FireRedAsrDemo](src/Components/Demos/FireRedAsrDemo), [DoubaoOnlineAsrDemo](src/Components/Demos/DoubaoOnlineAsrDemo) | Local or online speech recognition |
| Speaker verification | [CampPlusSpeakerLiveDemo](src/Components/Demos/CampPlusSpeakerLiveDemo), [WeSpeakerSpeakerLiveDemo](src/Components/Demos/WeSpeakerSpeakerLiveDemo) | Speaker enrollment and real-time detection |
| Language models | [OpenAILlmDemo](src/Components/Demos/OpenAILlmDemo), [LLamaSharpLlmDemo](src/Components/Demos/LLamaSharpLlmDemo) | Online or local text generation and multi-turn conversations |
| Local speech synthesis | [Qwen3TtsDemo](src/Components/Demos/Qwen3TtsDemo), [VoxCPMTtsDemo](src/Components/Demos/VoxCPMTtsDemo), [HojoTtsDemo](src/Components/Demos/HojoTtsDemo) | Text synthesis and playback with different TTS models |
| Online speech synthesis | [DoubaoOnlineTtsDemo](src/Components/Demos/DoubaoOnlineTtsDemo) | Doubao online speech synthesis |
| Text-only conversation | [ConversationTextDemo](src/Assistant/Demos/ConversationTextDemo) | Consumes the conversation stream without audio devices; multi-turn history and context memory |
| Complete assistant | [VoiceAssistantDemo](src/Assistant/Demos/VoiceAssistantDemo) | Wake word detection, voice question-and-answer, speaker verification, interruption, and tool calling |

## Related Documentation

Some linked documents are in Chinese.

- [Assistant architecture and capability combinations](docs/voicebox-assistant-architecture.md)
- [Conversation module](src/Assistant/VoiceBox.Assistant.Conversation/README.md) · [MCP tool source](src/Assistant/VoiceBox.Assistant.Conversation.Mcp/README.md)
- [OpenAI-compatible LLM](src/Components/VoiceBox.Llm.OpenAI/README.md)
- [Confucius4 ASR](src/Components/VoiceBox.Asr.Confucius4/README.md) · [VoxCPM TTS](src/Components/VoiceBox.Tts.VoxCPM/README.md) · [Streaming speaker verification](src/Components/VoiceBox.Speaker.Streaming/README.md) · [WeSpeaker speaker verification](src/Components/VoiceBox.Speaker.WeSpeaker/README.md)
- [Double-talk detection](src/Components/VoiceBox.Dtd.RenderAware/README.md) · [Speaker verification benchmarks](src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark/README.md) · [AEC / interruption benchmarks](src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/README.md) · [Noise reduction benchmarks](src/Components/Test/VoiceBox.Dnr.Benchmark/README.md)
- [WebRTC APM native build](native/webrtc-apm/README.md) · [WeTextProcessing native build](native/wetext-processor/README.md) · [Jetson ONNX Runtime build](docs/jetson-onnxruntime-1.29.0-build.md)
- [Model export and validation scripts](scripts) · [Assistant tests and benchmarks](src/Assistant/Test) · [Component tests and benchmarks](src/Components/Test)

## Acknowledgments

This project uses or draws on the following projects, models, and SDKs. Thanks to their authors and communities:

| Purpose | Projects |
| --- | --- |
| Audio capture and playback | [PortAudio](https://github.com/PortAudio/portaudio), [miniaudio](https://github.com/mackron/miniaudio), [MiniAudioEx](https://www.nuget.org/packages/JAJ.Packages.MiniAudioEx) |
| Audio coding and resampling | [Concentus](https://github.com/lostromb/concentus), [SpeexDSP](https://github.com/xiph/speexdsp) |
| Audio preprocessing and echo cancellation | [WebRTC](https://webrtc.googlesource.com/src/), [DFSMN AEC](https://www.modelscope.cn/models/iic/speech_dfsmn_aec_psm_16k), [DTLN-aec](https://github.com/breizhn/DTLN-aec) |
| Noise reduction | [RNNoise](https://github.com/xiph/rnnoise), [RNNoise.NET](https://github.com/Yellow-Dog-Man/RNNoise.Net), [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), [DPDFNet](https://github.com/ceva-ip/DPDFNet), [Hush](https://github.com/pulp-vision/Hush) |
| Voice activity detection | [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD), [Silero VAD](https://github.com/snakers4/silero-vad) |
| Wake word detection | [FunASR](https://github.com/modelscope/FunASR), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [openWakeWord](https://github.com/dscripka/openWakeWord) |
| Speech recognition | [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), [Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2), [FireRedASR2](https://github.com/FireRedTeam/FireRedASR2S), ONNX ASR implementations by [manyeyes](https://github.com/manyeyes) |
| Speaker verification | [CAM++ / 3D-Speaker](https://github.com/modelscope/3D-Speaker), [WeSpeaker](https://github.com/wenet-e2e/wespeaker) |
| Speech synthesis | [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [VoxCPM](https://github.com/OpenBMB/VoxCPM) |
| Text and phoneme processing | [Misaki](https://github.com/hexgrad/misaki), [WeTextProcessing](https://github.com/wenet-e2e/WeTextProcessing), [DeepPhonemizer](https://github.com/as-ideas/DeepPhonemizer) |
| Model inference | [ONNX Runtime](https://github.com/microsoft/onnxruntime), [LLamaSharp](https://github.com/SciSharp/LLamaSharp), [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Online models and tool protocols | [OpenAI .NET SDK](https://github.com/openai/openai-dotnet), [MCP C# SDK](https://github.com/modelcontextprotocol/csharp-sdk) |

## License

VoiceBox code is licensed under the [Apache License 2.0](LICENSE). Third-party code, native libraries, model weights, and voice assets are subject to their respective licenses. Review the license terms of the relevant projects and model packages when using or distributing them.
