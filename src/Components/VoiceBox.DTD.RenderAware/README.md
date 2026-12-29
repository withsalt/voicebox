# VoiceBox.DTD.RenderAware

Independent streaming render-aware double-talk detection for VoiceBox.

```csharp
using Microsoft.Extensions.Options;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;

using IRenderAwareDtdService detector = new RenderAwareDtdService(
    Options.Create(new RenderAwareDtdOptions
    {
        Threshold = 0.55f,
    }));

if (detector.Process(microphoneHop, renderHop, 1, 16000) is { } result)
{
    Console.WriteLine(
        $"{result.Timestamp}: raw={result.Probability:F3}, " +
        $"smooth={result.SmoothedProbability:F3}, near-end={result.IsNearEndSpeech}");
}
```

Each service instance owns overlap and recurrent state for one synchronized
microphone/render stream. Public methods are serialized and do not modify input
buffers. Call `Reset` on stream discontinuities. The first 20 ms hop only warms
the 40 ms model window.

The packaged `0.55` decision threshold is a validation-set operating point, not
a universal barge-in setting. Production deployments must calibrate it against
their device, acoustic path, latency alignment, and false-interruption target.

## Speaker-Conditioned Mode (Contract v2.1)

The package also ships a dual-output speaker-conditioned DTD model
(`runtimes/models/dtd/speaker-conditioned/speaker_conditioned_dtd.onnx`,
`arch_e_dual`), enabled via `RenderAwareDtdOptions.EnableSpeakerConditioning = true`:

- Preserves the general `nearend_probability` head (`Threshold = 0.55`) and adds
  a target-speaker `target_nearend_probability` head (`TargetThreshold = 0.86`).
- Accepts an optional post-AEC microphone tap (`microphone_after_aec`) and a
  256-dim L2-normalized owner embedding trained against `VoiceBox.Speaker.Streaming`
  (`model_id = voicebox_streamsv_256_fl12m_v1`, `ModelDigest = 8a84a0fa58d4dfc801ffbfaa8cf8d93f251c490fa43f34f1c1d492d8ca005842`).
- Inside `VoiceBox.Assistant`, speaker-conditioned DTD is enabled automatically
  whenever both online speaker verification (`Speaker.Confirmation.Enable = true`)
  and barge-in are active, and disabled automatically when speaker verification
  is off.
