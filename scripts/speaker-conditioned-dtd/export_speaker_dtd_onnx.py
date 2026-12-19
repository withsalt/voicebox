from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from speaker_dtd_model import (
    SpeakerConditionedDtd,
    SpeakerDtdConfig,
    StreamingDualTapSpeakerDtdWrapper,
    StreamingSpeakerDtdWrapper,
)
from wespeaker_extractor import EXPECTED_WESPEAKER_SHA256


def add_metadata(path: Path, metadata: dict[str, str]) -> None:
    graph = onnx.load(str(path))
    del graph.metadata_props[:]
    for key, value in metadata.items():
        item = graph.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def verify_streaming_parity(
    wrapper: StreamingSpeakerDtdWrapper | StreamingDualTapSpeakerDtdWrapper,
    onnx_path: Path,
    frames: int = 200,
) -> dict[str, Any]:
    """200-frame streaming parity covering has_speaker=0->1, has_after_aec=1->0->1, speaker switch, ResetSpeakerState, and Reset."""
    rng = np.random.default_rng(20261218)
    mic = rng.normal(0.0, 0.08, (frames, 640)).astype(np.float32)
    ren = rng.normal(0.0, 0.08, (frames, 640)).astype(np.float32)
    post = rng.normal(0.0, 0.05, (frames, 640)).astype(np.float32)

    emb_a = rng.normal(0.0, 1.0, (1, 256)).astype(np.float32)
    emb_a /= np.linalg.norm(emb_a)
    emb_b = rng.normal(0.0, 1.0, (1, 256)).astype(np.float32)
    emb_b /= np.linalg.norm(emb_b)
    emb_zero = np.zeros((1, 256), dtype=np.float32)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    cfg = wrapper.model.config
    uses_cmn = cfg.uses_cmn_state
    uses_dual = cfg.uses_dual_tap
    t_sn, t_ss, t_sc = wrapper.model.initial_states(1)
    o_sn = t_sn.numpy().copy()
    o_ss = t_ss.numpy().copy()
    o_sc = t_sc.numpy().copy() if uses_cmn and t_sc is not None else None

    max_p_near = 0.0
    max_p_target = 0.0
    max_s_near = 0.0
    max_s_spk = 0.0
    max_s_cmn = 0.0
    max_m0_target = 0.0

    with torch.inference_mode():
        for i in range(frames):
            # Phase schedule:
            # 0..39:   has_speaker=0, has_after_aec=1 (verify p_target == 0)
            # 40..79:  has_speaker=1 (emb_a), has_after_aec=1 + ResetSpeakerState()
            # 80..109: has_speaker=1 (emb_a), has_after_aec=0 (AEC fallback with zeroed post buffer!)
            # 110..159: switch emb_a -> emb_b, has_after_aec=1 + ResetSpeakerState()
            # 160..199: full Reset(), emb_b, has_after_aec=1
            if i < 40:
                cur_emb, cur_has = emb_zero, np.zeros((1, 1), dtype=np.float32)
            elif i < 110:
                if i == 40:
                    t_ss.zero_()
                    o_ss.fill(0.0)
                cur_emb, cur_has = emb_a, np.ones((1, 1), dtype=np.float32)
            else:
                if i == 110:
                    t_ss.zero_()
                    o_ss.fill(0.0)
                if i == 160:
                    t_sn.zero_()
                    t_ss.zero_()
                    o_sn.fill(0.0)
                    o_ss.fill(0.0)
                    if uses_cmn and t_sc is not None and o_sc is not None:
                        t_sc.zero_()
                        o_sc.fill(0.0)
                cur_emb, cur_has = emb_b, np.ones((1, 1), dtype=np.float32)

            cur_has_aec = np.zeros((1, 1), dtype=np.float32) if (80 <= i < 110) else np.ones((1, 1), dtype=np.float32)
            cur_post = np.zeros((1, 640), dtype=np.float32) if (80 <= i < 110) else post[i : i + 1]

            m_t = torch.from_numpy(mic[i : i + 1])
            r_t = torch.from_numpy(ren[i : i + 1])
            e_t = torch.from_numpy(cur_emb)
            h_t = torch.from_numpy(cur_has)

            if uses_dual:
                p_t = torch.from_numpy(cur_post)
                ha_t = torch.from_numpy(cur_has_aec)
                assert t_sc is not None and o_sc is not None
                tp_n, tp_t, t_sn, t_ss, t_sc = wrapper(m_t, r_t, p_t, ha_t, t_sn, t_ss, e_t, h_t, t_sc)
                feed = {
                    "microphone": mic[i : i + 1],
                    "render": ren[i : i + 1],
                    "microphone_after_aec": cur_post,
                    "has_after_aec": cur_has_aec,
                    "state_near_in": o_sn,
                    "state_spk_in": o_ss,
                    "speaker_embedding": cur_emb,
                    "has_speaker": cur_has,
                    "state_cmn_in": o_sc,
                }
                op_n, op_t, o_sn, o_ss, o_sc = session.run(None, feed)
                max_s_cmn = max(max_s_cmn, float(np.max(np.abs(t_sc.numpy() - o_sc))))
            elif uses_cmn:
                tp_n, tp_t, t_sn, t_ss, t_sc = wrapper(m_t, r_t, t_sn, t_ss, e_t, h_t, t_sc)
                feed = {
                    "microphone": mic[i : i + 1],
                    "render": ren[i : i + 1],
                    "state_near_in": o_sn,
                    "state_spk_in": o_ss,
                    "speaker_embedding": cur_emb,
                    "has_speaker": cur_has,
                    "state_cmn_in": o_sc,
                }
                op_n, op_t, o_sn, o_ss, o_sc = session.run(None, feed)
                max_s_cmn = max(max_s_cmn, float(np.max(np.abs(t_sc.numpy() - o_sc))))
            else:
                tp_n, tp_t, t_sn, t_ss = wrapper(m_t, r_t, t_sn, t_ss, e_t, h_t)
                feed = {
                    "microphone": mic[i : i + 1],
                    "render": ren[i : i + 1],
                    "state_near_in": o_sn,
                    "state_spk_in": o_ss,
                    "speaker_embedding": cur_emb,
                    "has_speaker": cur_has,
                }
                op_n, op_t, o_sn, o_ss = session.run(None, feed)

            max_p_near = max(max_p_near, float(np.max(np.abs(tp_n.numpy() - op_n))))
            max_p_target = max(max_p_target, float(np.max(np.abs(tp_t.numpy() - op_t))))
            max_s_near = max(max_s_near, float(np.max(np.abs(t_sn.numpy() - o_sn))))
            max_s_spk = max(max_s_spk, float(np.max(np.abs(t_ss.numpy() - o_ss))))
            if i < 40:
                max_m0_target = max(max_m0_target, float(np.max(np.abs(op_t))))

    return {
        "frames": frames,
        "phases_verified": ["has_speaker=0", "0->1_reset_spk_only", "has_after_aec=0_fallback", "speaker_switch_reset_spk_only", "full_reset"],
        "p_near_max_abs": max_p_near,
        "p_target_max_abs": max_p_target,
        "state_near_max_abs": max_s_near,
        "state_spk_max_abs": max_s_spk,
        "state_cmn_max_abs": max_s_cmn,
        "has_speaker_0_target_max_abs": max_m0_target,
        "passed": max(max_p_near, max_p_target, max_s_near, max_s_spk, max_s_cmn) <= 1e-4 and max_m0_target == 0.0,
    }


def export_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    *,
    opset: int = 17,
    parity_frames: int = 200,
) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = SpeakerDtdConfig(**ckpt["model_config"])
    model = SpeakerConditionedDtd(cfg).eval()
    model.load_state_dict(ckpt["model_state"], strict=True)
    target_temp = float(ckpt.get("target_temperature", 1.0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mic = torch.zeros(1, cfg.frame_length, dtype=torch.float32)
    ren = torch.zeros(1, cfg.frame_length, dtype=torch.float32)
    sn, ss, sc = model.initial_states(1)
    emb = torch.zeros(1, cfg.speaker_embedding_dim, dtype=torch.float32)
    has_spk = torch.zeros(1, 1, dtype=torch.float32)

    if cfg.uses_dual_tap:
        assert sc is not None
        wrapper: StreamingSpeakerDtdWrapper | StreamingDualTapSpeakerDtdWrapper = StreamingDualTapSpeakerDtdWrapper(
            model, target_temperature=target_temp
        ).eval()
        post = torch.zeros(1, cfg.frame_length, dtype=torch.float32)
        has_aec = torch.ones(1, 1, dtype=torch.float32)
        dummy_in = (mic, ren, post, has_aec, sn, ss, emb, has_spk, sc)
        in_names = [
            "microphone",
            "render",
            "microphone_after_aec",
            "has_after_aec",
            "state_near_in",
            "state_spk_in",
            "speaker_embedding",
            "has_speaker",
            "state_cmn_in",
        ]
        out_names = ["nearend_probability", "target_nearend_probability", "state_near_out", "state_spk_out", "state_cmn_out"]
    elif cfg.uses_cmn_state:
        assert sc is not None
        wrapper = StreamingSpeakerDtdWrapper(model, target_temperature=target_temp).eval()
        dummy_in = (mic, ren, sn, ss, emb, has_spk, sc)
        in_names = ["microphone", "render", "state_near_in", "state_spk_in", "speaker_embedding", "has_speaker", "state_cmn_in"]
        out_names = ["nearend_probability", "target_nearend_probability", "state_near_out", "state_spk_out", "state_cmn_out"]
    else:
        wrapper = StreamingSpeakerDtdWrapper(model, target_temperature=target_temp).eval()
        dummy_in = (mic, ren, sn, ss, emb, has_spk)
        in_names = ["microphone", "render", "state_near_in", "state_spk_in", "speaker_embedding", "has_speaker"]
        out_names = ["nearend_probability", "target_nearend_probability", "state_near_out", "state_spk_out"]

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            dummy_in,
            str(output_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=None,
            do_constant_folding=True,
            opset_version=opset,
            dynamo=False,
        )

    c = model.complexity()
    metadata = {
        "model_type": "speaker-conditioned-render-aware-dtd",
        "model_version": "2.1" if cfg.uses_dual_tap else "2",
        "speaker_conditioning": "true",
        "dual_tap_after_aec": "true" if cfg.uses_dual_tap else "false",
        "speaker_arch": cfg.speaker_arch,
        "mic_norm_mode": cfg.mic_norm_mode,
        "sample_rate": str(cfg.sample_rate),
        "frame_length": str(cfg.frame_length),
        "hop_length": str(cfg.hop_length),
        "input_names": ",".join(in_names),
        "output_names": ",".join(out_names),
        "audio_input_shape": f"1,{cfg.frame_length}",
        "state_near_shape": f"3,1,{cfg.hidden_size}",
        "state_spk_shape": f"{cfg.speaker_state_layers},1,{cfg.speaker_hidden_size}",
        "speaker_embedding_dim": str(cfg.speaker_embedding_dim),
        "speaker_encoder_id": "wespeaker_cnceleb_resnet34",
        "speaker_encoder_sha256": EXPECTED_WESPEAKER_SHA256,
        "enrollment_window_ms": "500",
        "decision_threshold": str(ckpt.get("decision_threshold", 0.55)),
        "target_decision_threshold": str(ckpt.get("target_decision_threshold", 0.50)),
        "target_temperature": str(target_temp),
        "total_parameters": str(c.total_parameters),
        "trainable_parameters": str(c.trainable_parameters),
        "streaming_mmacs_per_second": f"{c.total_macs_per_second / 1e6:.4f}",
    }
    if cfg.uses_cmn_state:
        metadata["state_cmn_shape"] = f"1,{cfg.cmn_state_dim}"

    add_metadata(output_path, metadata)
    contract_path = output_path.with_suffix(".contract.json")
    contract_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    parity = verify_streaming_parity(wrapper, output_path, frames=parity_frames)
    parity_path = output_path.with_suffix(".parity.json")
    parity_path.write_text(json.dumps(parity, ensure_ascii=False, indent=2), encoding="utf-8")
    if not parity["passed"]:
        raise RuntimeError(f"ONNX 200-frame streaming parity FAILED: {parity}")

    size_mb = round(output_path.stat().st_size / (1024 * 1024), 3)
    result = {
        "onnx": str(output_path),
        "onnx_size_mb": size_mb,
        "contract": str(contract_path),
        "parity_file": str(parity_path),
        "parity": parity,
        "metadata": metadata,
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Speaker-Conditioned DTD ONNX Contract v2 with 200-frame parity.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--parity-frames", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = export_checkpoint(args.checkpoint, args.output, opset=args.opset, parity_frames=args.parity_frames)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
