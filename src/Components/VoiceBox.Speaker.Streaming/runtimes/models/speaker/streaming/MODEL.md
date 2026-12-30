# VoiceBox Streaming Speaker Model

This package contains the causal streaming 256-dim speaker verification bundle
trained specifically for `VoiceBox.Assistant`.

## Packaged Artifacts

- `stream_sv_encoder.onnx` — BN-folded dynamic causal encoder (`F_L_12M`)
- `stream_sv_head.bin` — `VBXH` v1 binary projection head (`LayerNorm(1024) -> Linear(1024->256) -> L2Norm`) and global FBank statistics
- `config.ini` — validated model geometry and normalization contract
- `cohort.bin` — `VBXC` FP16 AS-Norm cohort (2,500 unseen speakers, bound to `ModelDigest`)

## Runtime Contract

- `model_id`: `voicebox_streamsv_256_fl12m_v1` (`variant=F_L_12M`)
- Combined SHA-256 `ModelDigest` (`stream_sv_encoder.onnx` + `stream_sv_head.bin` + `config.ini`):
  `8a84a0fa58d4dfc801ffbfaa8cf8d93f251c490fa43f34f1c1d492d8ca005842`
- Audio: 16 kHz mono `float32` in `[-1, 1]`
- Frontend: stateless 80-bin Kaldi Povey log-mel FBank (400-sample / 25 ms window, 160-sample / 10 ms shift, per-frame gain removal + anchor CMVN + `clamp(-5, 5)`)
- Causal step: 320 samples (20 ms, 2x stem subsampling); default chunk 1280 samples (80 ms, configurable multiple of 20 ms)
- Inputs: `fbank_chunk [B, 2*S, 80]`, `cache_in [B, 90960]` (`B = 1` single-stream or `B = 2` playback dual-stream)
- Outputs: `h [B, S, 512]`, `w [B, S, 512]` (positive ASTP weights), `q_prob [B, S]`, `cache_out [B, 90960]`
- Embedding: 256-dim L2-normalized vector (shared between online progressive ASTP pooling, offline enrollment, and `VoiceBox.Dtd.RenderAware` speaker-conditioned DTD)

The library references `Microsoft.ML.OnnxRuntime.Managed` only; consuming executables
must provide a matching native ONNX Runtime package (e.g., `Microsoft.ML.OnnxRuntime`
or `Microsoft.ML.OnnxRuntime.Gpu`).
