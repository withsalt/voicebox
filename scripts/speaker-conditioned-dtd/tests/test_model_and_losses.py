from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from speaker_dtd_model import SpeakerConditionedDtd, SpeakerDtdConfig
from speaker_dtd_objectives import (
    SpeakerLossConfig,
    WeSpeakerCentroidAamSoftmax,
    compute_speaker_dtd_losses,
    log1mexp,
)


class ModelAndLossesTests(unittest.TestCase):
    def test_log1mexp_numerical_accuracy_and_finite_grads(self) -> None:
        xs = torch.tensor([-50.0, -20.0, -5.0, -1.0, -0.693147, -0.1, -1e-4, -1e-6], dtype=torch.float64, requires_grad=True)
        exact = torch.log(1.0 - torch.exp(xs))
        approx = log1mexp(xs.float()).double()
        self.assertLess((approx - exact).abs().max().item(), 1e-4)

        xf = torch.tensor([-40.0, -10.0, -0.5, -1e-4, 0.0], dtype=torch.float32, requires_grad=True)
        y = log1mexp(xf).sum()
        y.backward()
        self.assertTrue(torch.all(torch.isfinite(xf.grad)))

    def test_arch_d_aam_infonce_distill_and_frozen_backbone(self) -> None:
        cfg = SpeakerDtdConfig(speaker_arch="arch_d", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg)
        model.train(True)

        b, t_samples, t_frames = 6, 16000 * 2, (16000 * 2 - 640) // 320 + 1
        mic = torch.randn(b, t_samples) * 0.1
        ren = torch.randn(b, t_samples) * 0.1
        centroids = torch.randn(50, 256)
        centroids = centroids / centroids.norm(dim=-1, keepdim=True)
        aam_head = WeSpeakerCentroidAamSoftmax(centroids, scale=24.0, margin=0.20)

        t_cls = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.long)
        i_cls = torch.tensor([-1, 10, -1, 11, -1, -1], dtype=torch.long)
        emb = torch.stack([centroids[c] if c >= 0 else torch.zeros(256) for c in t_cls])
        t_imp_emb = torch.stack([centroids[c] if c >= 0 else torch.zeros(256) for c in i_cls])
        has_spk = torch.tensor([[1.0], [1.0], [1.0], [1.0], [1.0], [0.0]])

        y_near = torch.zeros(b, t_frames)
        y_target = torch.zeros(b, t_frames)
        for i in range(5):
            y_near[i, 10:55] = 1.0
        y_target[0, 10:55] = 1.0
        y_target[2, 10:55] = 1.0
        y_target[4, 10:55] = 1.0
        short_onset = torch.zeros(b, t_frames)
        short_onset[0, 10] = 1.0

        batch = {
            "has_speaker": has_spk,
            "y_near": y_near,
            "y_target": y_target,
            "overlap_mask": torch.zeros(b, t_frames),
            "ambiguous_overlap_mask": torch.zeros(b, t_frames),
            "short_onset_mask": short_onset,
            "has_short": torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "scenario_id": torch.tensor([0, 2, 0, 2, 3, 7], dtype=torch.long),
            "ser_db": torch.tensor([0.0, 0.0, -5.0, -5.0, 99.0, 0.0]),
            "teacher_target_emb": emb.clone(),
            "teacher_impostor_emb": t_imp_emb.clone(),
            "target_train_cls": t_cls,
            "impostor_train_cls": i_cls,
        }

        model.zero_grad(set_to_none=True)
        out = model(mic, ren, emb, has_spk)
        loss, metrics = compute_speaker_dtd_losses(
            out,
            batch,
            SpeakerLossConfig(w_emb_win=1.5, w_aam=0.25, w_infonce=0.30),
            aam_head=aam_head,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["loss_aam"], 0.0)
        self.assertGreater(metrics["loss_infonce"], 0.0)
        self.assertGreater(metrics["loss_emb_win"], 0.0)
        loss.backward()

        for name, p in model.backbone.named_parameters():
            self.assertIsNone(p.grad, f"Frozen backbone got grad: {name}")
        grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(grad_norms), 0)
        self.assertTrue(all(torch.isfinite(torch.tensor(g)) for g in grad_norms))
        self.assertGreater(sum(grad_norms), 0.0)

    def test_arch_e_streaming_parity_and_pnear_gated_cmn(self) -> None:
        cfg = SpeakerDtdConfig(speaker_arch="arch_e", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg).eval()
        self.assertEqual(cfg.speaker_state_layers, 4)
        self.assertEqual(cfg.cmn_state_dim, 81)

        torch.manual_seed(7)
        t_frames = 60
        t_samples = (t_frames - 1) * 320 + 640
        mic = torch.zeros(1, t_samples)
        ren = torch.zeros(1, t_samples)
        # First 30 hops pure silence, next 30 hops speech+render
        mic[:, 30 * 320 :] = torch.randn(1, t_samples - 30 * 320) * 0.1
        ren[:, 15 * 320 :] = torch.randn(1, t_samples - 15 * 320) * 0.08
        emb = torch.randn(1, 256)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        has_spk = torch.ones(1, 1)

        with torch.no_grad():
            full_out = model(mic, ren, emb, has_spk)
            sn, ss, sc = model.initial_states(1)
            step_near, step_tgt, step_cos = [], [], []
            for t in range(t_frames):
                m_f = mic[:, t * 320 : t * 320 + 640]
                r_f = ren[:, t * 320 : t * 320 + 640]
                o = model(m_f, r_f, emb, has_spk, state_near=sn, state_spk=ss, state_cmn=sc)
                sn, ss, sc = o.state_near, o.state_spk, o.state_cmn
                step_near.append(o.p_near)
                step_tgt.append(o.p_target)
                step_cos.append(o.cos_sim)

        p_near_s = torch.cat(step_near, dim=1)
        p_tgt_s = torch.cat(step_tgt, dim=1)
        cos_s = torch.cat(step_cos, dim=1)
        self.assertLess((full_out.p_near - p_near_s).abs().max().item(), 1e-5)
        self.assertLess((full_out.p_target - p_tgt_s).abs().max().item(), 1e-5)
        self.assertLess((full_out.cos_sim - cos_s).abs().max().item(), 1e-5)
        self.assertLess((full_out.state_cmn - sc).abs().max().item(), 1e-5)
        self.assertTrue(torch.all(torch.isfinite(sc)))

    def test_arch_f_streaming_parity_and_deecho(self) -> None:
        cfg = SpeakerDtdConfig(speaker_arch="arch_f", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg).eval()
        self.assertEqual(cfg.speaker_state_layers, 51)
        self.assertEqual(cfg.cmn_state_dim, 82)

        torch.manual_seed(11)
        t_frames = 40
        t_samples = (t_frames - 1) * 320 + 640
        mic = torch.zeros(1, t_samples)
        ren = torch.zeros(1, t_samples)
        mic[:, 15 * 320 :] = torch.randn(1, t_samples - 15 * 320) * 0.1
        ren[:, 5 * 320 :] = torch.randn(1, t_samples - 5 * 320) * 0.08
        emb = torch.randn(1, 256)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        has_spk = torch.ones(1, 1)

        with torch.no_grad():
            full_out = model(mic, ren, emb, has_spk)
            self.assertIsNotNone(full_out.clean_mel_hat)
            self.assertEqual(tuple(full_out.clean_mel_hat.shape), (1, 2 * t_frames, 80))
            sn, ss, sc = model.initial_states(1)
            step_near, step_tgt, step_cos = [], [], []
            for t in range(t_frames):
                m_f = mic[:, t * 320 : t * 320 + 640]
                r_f = ren[:, t * 320 : t * 320 + 640]
                o = model(m_f, r_f, emb, has_spk, state_near=sn, state_spk=ss, state_cmn=sc)
                sn, ss, sc = o.state_near, o.state_spk, o.state_cmn
                step_near.append(o.p_near)
                step_tgt.append(o.p_target)
                step_cos.append(o.cos_sim)

        self.assertLess((full_out.p_near - torch.cat(step_near, dim=1)).abs().max().item(), 1e-5)
        self.assertLess((full_out.p_target - torch.cat(step_tgt, dim=1)).abs().max().item(), 1e-5)
        self.assertLess((full_out.cos_sim - torch.cat(step_cos, dim=1)).abs().max().item(), 1e-5)
        self.assertLess((full_out.state_spk - ss).abs().max().item(), 2e-5)
        self.assertLess((full_out.state_cmn - sc).abs().max().item(), 1e-5)

    def test_arch_e_dual_streaming_parity_and_aec_fallback(self) -> None:
        cfg = SpeakerDtdConfig(speaker_arch="arch_e_dual", mic_norm_mode="freq_ema_cmn")
        model = SpeakerConditionedDtd(cfg).eval()
        self.assertEqual(cfg.speaker_state_layers, 4)
        self.assertEqual(cfg.cmn_state_dim, 162)
        self.assertTrue(cfg.uses_dual_tap)

        torch.manual_seed(17)
        t_frames = 60
        t_samples = (t_frames - 1) * 320 + 640
        mic = torch.zeros(1, t_samples)
        ren = torch.zeros(1, t_samples)
        post = torch.zeros(1, t_samples)
        mic[:, 20 * 320 :] = torch.randn(1, t_samples - 20 * 320) * 0.1
        ren[:, 10 * 320 :] = torch.randn(1, t_samples - 10 * 320) * 0.08
        post[:, 20 * 320 :] = torch.randn(1, t_samples - 20 * 320) * 0.06
        emb = torch.randn(1, 256)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        has_spk = torch.ones(1, 1)
        has_aec = torch.ones(1, 1)

        with torch.no_grad():
            full_out = model(mic, ren, emb, has_spk, microphone_after_aec=post, has_after_aec=has_aec)
            sn, ss, sc = model.initial_states(1)
            step_near, step_tgt, step_cos = [], [], []
            for t in range(t_frames):
                m_f = mic[:, t * 320 : t * 320 + 640]
                r_f = ren[:, t * 320 : t * 320 + 640]
                p_f = post[:, t * 320 : t * 320 + 640]
                o = model(
                    m_f,
                    r_f,
                    emb,
                    has_spk,
                    state_near=sn,
                    state_spk=ss,
                    state_cmn=sc,
                    microphone_after_aec=p_f,
                    has_after_aec=has_aec,
                )
                sn, ss, sc = o.state_near, o.state_spk, o.state_cmn
                step_near.append(o.p_near)
                step_tgt.append(o.p_target)
                step_cos.append(o.cos_sim)

            self.assertLess((full_out.p_near - torch.cat(step_near, dim=1)).abs().max().item(), 1e-5)
            self.assertLess((full_out.p_target - torch.cat(step_tgt, dim=1)).abs().max().item(), 1e-5)
            self.assertLess((full_out.cos_sim - torch.cat(step_cos, dim=1)).abs().max().item(), 1e-5)
            self.assertLess((full_out.state_cmn - sc).abs().max().item(), 1e-5)

            # Verify p_near invariance AND clean has_after_aec=0 fallback (even with garbage/zeros in post!)
            out_fb_zeros = model(
                mic,
                ren,
                emb,
                has_spk,
                microphone_after_aec=torch.zeros_like(post),
                has_after_aec=torch.zeros(1, 1),
            )
            out_fb_rand = model(
                mic,
                ren,
                emb,
                has_spk,
                microphone_after_aec=torch.randn_like(post) * 10.0,
                has_after_aec=torch.zeros(1, 1),
            )
            self.assertEqual((full_out.p_near - out_fb_zeros.p_near).abs().max().item(), 0.0)
            self.assertLess((out_fb_zeros.p_target - out_fb_rand.p_target).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
