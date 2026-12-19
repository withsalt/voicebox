from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from speaker_dtd_model import SpeakerConditionedDtd, SpeakerDtdConfig, _causal_ema_sequence

CANDIDATE01_CKPT = Path(r"E:\Projects\render-aware-dtd\artifacts-v6\candidate-01\checkpoints\epoch-147.pt")
ORIG_DTD_MODEL_PATH = Path(r"E:\Projects\voicebox\scripts\render-aware-dtd\dtd_model.py")


def _load_original_dtd_module():
    spec = importlib.util.spec_from_file_location("orig_render_aware_dtd_model", ORIG_DTD_MODEL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Candidate01SplitParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CANDIDATE01_CKPT.exists():
            raise unittest.SkipTest(f"Checkpoint not found: {CANDIDATE01_CKPT}")
        cls.orig_mod = _load_original_dtd_module()
        ckpt = torch.load(CANDIDATE01_CKPT, map_location="cpu", weights_only=False)
        cls.orig_cfg = cls.orig_mod.DtdModelConfig(**ckpt["model_config"])
        cls.orig_model = cls.orig_mod.RenderAwareDtd(cls.orig_cfg).eval()
        cls.orig_model.load_state_dict(ckpt["model_state"], strict=True)

    def test_sequence_and_streaming_parity_below_1e6(self) -> None:
        rng = np.random.default_rng(20261218)
        mic_np = rng.normal(0.0, 0.12, (2, 16000 * 4)).astype(np.float32)
        ren_np = rng.normal(0.0, 0.12, (2, 16000 * 4)).astype(np.float32)
        mic = torch.from_numpy(mic_np)
        ren = torch.from_numpy(ren_np)
        emb = torch.from_numpy(rng.normal(0.0, 1.0, (2, 256)).astype(np.float32))

        with torch.inference_mode():
            orig_logits, orig_state = self.orig_model(mic, ren)
            orig_prob = torch.sigmoid(orig_logits)

        for arch in ("arch_a", "arch_b", "arch_c"):
            for norm_mode in ("none", "freq_cmvn", "freq_ema_cmn"):
                cfg = SpeakerDtdConfig(speaker_arch=arch, mic_norm_mode=norm_mode)
                model = SpeakerConditionedDtd(cfg)
                model.load_frozen_backbone(CANDIDATE01_CKPT)
                # Switch parent into train() mode to prove frozen backbone remains locked in eval()!
                model.train(True)

                for has_val in (0.0, 1.0):
                    has_spk = torch.full((2, 1), has_val, dtype=torch.float32)
                    with torch.inference_mode():
                        out = model(mic, ren, emb, has_spk)
                    logit_diff = (out.logit_near - orig_logits).abs().max().item()
                    prob_diff = (out.p_near - orig_prob).abs().max().item()
                    state_diff = (out.state_near - orig_state).abs().max().item()
                    self.assertLess(logit_diff, 2e-6, f"{arch}/{norm_mode}/m={has_val} logit_diff={logit_diff}")
                    self.assertLess(prob_diff, 1e-6, f"{arch}/{norm_mode}/m={has_val} prob_diff={prob_diff}")
                    self.assertLess(state_diff, 2e-6, f"{arch}/{norm_mode}/m={has_val} state_diff={state_diff}")
                    if has_val == 0.0:
                        self.assertEqual(out.p_target.abs().max().item(), 0.0)

        # 200-frame streaming step-by-step parity check
        cfg = SpeakerDtdConfig(speaker_arch="arch_a", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg).eval()
        model.load_frozen_backbone(CANDIDATE01_CKPT)

        frames = 200
        hop = 320
        total_samples = 640 + (frames - 1) * hop
        stream_mic = torch.from_numpy(rng.normal(0.0, 0.1, (1, total_samples)).astype(np.float32))
        stream_ren = torch.from_numpy(rng.normal(0.0, 0.1, (1, total_samples)).astype(np.float32))
        stream_emb = torch.from_numpy(rng.normal(0.0, 1.0, (1, 256)).astype(np.float32))
        stream_has = torch.ones((1, 1), dtype=torch.float32)

        orig_s = self.orig_model.initial_state(1)
        new_sn, new_ss, new_sc = model.initial_states(1)
        max_p_diff = 0.0
        max_s_diff = 0.0
        with torch.inference_mode():
            for i in range(frames):
                seg_m = stream_mic[:, i * hop : i * hop + 640]
                seg_r = stream_ren[:, i * hop : i * hop + 640]
                ol, orig_s = self.orig_model(seg_m, seg_r, orig_s)
                out = model(seg_m, seg_r, stream_emb, stream_has, new_sn, new_ss, new_sc)
                new_sn, new_ss, new_sc = out.state_near, out.state_spk, out.state_cmn
                max_p_diff = max(max_p_diff, (torch.sigmoid(ol) - out.p_near).abs().max().item())
                max_s_diff = max(max_s_diff, (orig_s - new_sn).abs().max().item())

        self.assertLess(max_p_diff, 1e-6, f"200-frame streaming p_near diff={max_p_diff}")
        self.assertLess(max_s_diff, 1e-6, f"200-frame streaming state_near diff={max_s_diff}")

    def test_residual_film_zero_init_and_causal_ema_equivalence(self) -> None:
        cfg = SpeakerDtdConfig(speaker_arch="arch_c", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg).eval()
        model.load_frozen_backbone(CANDIDATE01_CKPT)

        # Verify residual FiLM zero-init produces exact (0, 0) modulation (true identity, NOT zeroing input!)
        assert model.film is not None
        emb = torch.randn(3, 256)
        has_one = torch.ones(3, 1)
        stages = model.film(emb, has_one)
        for gamma, beta in stages:
            self.assertEqual(gamma.abs().max().item(), 0.0)
            self.assertEqual(beta.abs().max().item(), 0.0)

        # Verify vectorized sequence causal EMA == frame-by-frame recurrence (< 1e-6)
        x = torch.randn(2, 120, 80)
        s0 = torch.randn(2, 80)
        seq_vec, last_vec = _causal_ema_sequence(x, s0, alpha=0.08)
        s = s0.clone()
        step_outs = []
        for t in range(x.shape[1]):
            step_y, s = _causal_ema_sequence(x[:, t : t + 1, :], s, alpha=0.08)
            step_outs.append(step_y)
        seq_step = torch.cat(step_outs, dim=1)
        self.assertLess((seq_vec - seq_step).abs().max().item(), 1e-6)
        self.assertLess((last_vec - s).abs().max().item(), 1e-6)

        # Verify zero trainable params inside backbone & gradients never touch backbone
        self.assertEqual(sum(p.numel() for p in model.backbone.parameters() if p.requires_grad), 0)
        mic = torch.randn(2, 1600)
        ren = torch.randn(2, 1600)
        out = model(mic, ren, torch.randn(2, 256), torch.ones(2, 1))
        loss = out.logit_spk.square().mean() + out.z_emb.square().mean()
        loss.backward()
        for name, param in model.backbone.named_parameters():
            self.assertIsNone(param.grad, f"Backbone param received grad: {name}")

    def test_complexity_report(self) -> None:
        for arch in ("arch_a", "arch_b", "arch_c"):
            for norm in ("freq_cmvn", "freq_ema_cmn"):
                cfg = SpeakerDtdConfig(speaker_arch=arch, mic_norm_mode=norm)
                m = SpeakerConditionedDtd(cfg)
                c = m.complexity()
                print(
                    f"[{arch}/{norm}] total={c.total_parameters:,} trainable={c.trainable_parameters:,} "
                    f"frozen={c.frozen_parameters:,} total_MMAC/s={c.total_macs_per_second/1e6:.2f} "
                    f"(spk_MMAC/s={c.speaker_neural_macs_per_second/1e6:.2f})"
                )
                self.assertEqual(c.frozen_parameters, 1_656_577)


if __name__ == "__main__":
    unittest.main(verbosity=2)
