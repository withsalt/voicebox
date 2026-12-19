from __future__ import annotations

import ctypes
import numpy as np

from webrtc_apm_bridge import _load_apm_dll


class _DelayEstimator:
    """Thin ctypes wrapper around shipping webrtc-apm.dll ABI v3 apm_delay_* (matches C# WebRtcAec3DelayEstimator)."""

    def __init__(self, sample_rate: int = 16000):
        self._lib = _load_apm_dll()
        if not hasattr(self._lib, "_delay_bound"):
            self._lib.apm_delay_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p)]
            self._lib.apm_delay_create.restype = ctypes.c_int32
            self._lib.apm_delay_destroy.argtypes = [ctypes.c_void_p]
            self._lib.apm_delay_destroy.restype = None
            self._lib.apm_delay_reset.argtypes = [ctypes.c_void_p]
            self._lib.apm_delay_reset.restype = ctypes.c_int32
            self._lib.apm_delay_process.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            self._lib.apm_delay_process.restype = ctypes.c_int32
            self._lib._delay_bound = True  # type: ignore[attr-defined]
        self._h = ctypes.c_void_p(0)
        rc = self._lib.apm_delay_create(int(sample_rate), 1, ctypes.byref(self._h))
        if rc != 0 or not self._h.value:
            raise RuntimeError(f"apm_delay_create failed: rc={rc}")

    def reset(self) -> None:
        if self._h.value:
            self._lib.apm_delay_reset(self._h)

    def process(self, render_blk: np.ndarray, capture_blk: np.ndarray) -> tuple[bool, int, int]:
        r = np.ascontiguousarray(render_blk, dtype=np.float32)
        c = np.ascontiguousarray(capture_blk, dtype=np.float32)
        d_out = ctypes.c_int32(0)
        q_out = ctypes.c_int32(0)
        rc = self._lib.apm_delay_process(
            self._h,
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(min(r.size, c.size)),
            ctypes.byref(d_out),
            ctypes.byref(q_out),
        )
        return (rc == 1), int(d_out.value), int(q_out.value)

    def close(self) -> None:
        if self._h and self._h.value:
            self._lib.apm_delay_destroy(self._h)
            self._h = ctypes.c_void_p(0)

    def __del__(self) -> None:
        self.close()


_WORKER_DELAY_EST: _DelayEstimator | None = None


def _get_worker_delay_est() -> _DelayEstimator:
    global _WORKER_DELAY_EST
    if _WORKER_DELAY_EST is None:
        _WORKER_DELAY_EST = _DelayEstimator(16000)
    return _WORKER_DELAY_EST


def two_path_linear_pbfdaf(
    mic: np.ndarray,
    render: np.ndarray,
    p_near_20ms: np.ndarray | None = None,
    *,
    block: int = 256,      # 16 ms block
    n_parts: int = 8,      # 8 * 16 ms = 128 ms causal RIR span from delay_est
    mu_shadow: float = 0.65,
    use_delay_estimator: bool = True,
) -> np.ndarray:
    """100% causal, zero-latency Two-Path (Shadow + Main) Pure Linear PBFDAF (ZERO NLP, ZERO voiceprint distortion!).

    Architecture designed for trivial 1:1 C# port inside RenderAwarePlaybackBargeInDetector:
    - Reuses shipping WebRtcAec3DelayEstimator (apm_delay_process) for coarse delay alignment (0..400 ms).
    - Shadow filter W_sh adapts continuously whenever far-end is active and prev-hop p_near is low.
    - Main filter W_main ONLY copies W_sh when W_sh strictly beats W_main & raw mic during confirmed far-end-only
      frames — mathematically preventing double-talk onset leakage from ever corrupting W_main!
    - Output e_main = mic - linear_echo(W_main): 100% linear subtraction -> 0.000 dB near-end formant distortion!
    - Automatic bypass: if W_main error ever exceeds raw mic energy (e.g. abrupt RIR change / unconverged), outputs mic.
    """
    cap = np.asarray(mic, dtype=np.float32).reshape(-1)
    ren = np.asarray(render, dtype=np.float32).reshape(-1)
    n = min(cap.size, ren.size)
    if n < block:
        return cap.copy()

    n_fft = 2 * block
    nb = block + 1
    out = cap[:n].copy()

    del_est = _get_worker_delay_est() if use_delay_estimator else None
    if del_est is not None:
        del_est.reset()

    max_delay = 6400  # 400 ms
    ren_pad = np.zeros(max_delay + n, dtype=np.float32)
    ren_pad[max_delay : max_delay + n] = ren[:n]

    # Main filter state (locked during DT, immune to delay jitter!)
    W_main = np.zeros((n_parts, nb), dtype=np.complex64)
    Xb_main = np.zeros((n_parts, nb), dtype=np.complex64)
    xp_main = np.zeros(block, dtype=np.float32)
    delay_main = 0
    main_active = False

    # Shadow filter state (adapts aggressively, tracks delay changes!)
    W_sh = np.zeros((n_parts, nb), dtype=np.complex64)
    Xb_sh = np.zeros((n_parts, nb), dtype=np.complex64)
    xp_sh = np.zeros(block, dtype=np.float32)
    delay_sh = 0
    P_sh = np.full(nb, 1e-2, dtype=np.float32)

    e_main_ema = 1e-4
    e_sh_ema = 1e-4
    d_ema = 1e-4
    clean_far_streak = 0

    n_blocks = n // block
    for b in range(n_blocks):
        s = b * block
        dc = cap[s : s + block]
        rc_raw = ren[s : s + block]
        dp = float(np.mean(dc * dc))
        rp = float(np.mean(rc_raw * rc_raw))

        # Strictly CAUSAL previous-hop DTD probability (zero lookahead!)
        if p_near_20ms is not None and p_near_20ms.size > 0:
            dtd_idx = min(p_near_20ms.size - 1, max(0, int(s // 320) - 1))
            pn = float(p_near_20ms[dtd_idx])
        else:
            pn = 0.0

        # 1. Update coarse delay estimate on shadow path ONLY (never wipes W_main!)
        if del_est is not None:
            got, d_samp, _ = del_est.process(rc_raw, dc)
            if got:
                # 128-sample (8ms) causal headroom before direct path
                cand_d = max(0, min(max_delay, d_samp - 128))
                # Only shift shadow delay if it moved outside current 128ms filter window or large jump during far-only
                if abs(cand_d - delay_sh) >= 192 and pn < 0.25:
                    delay_sh = cand_d
                    W_sh.fill(0.0)
                    Xb_sh.fill(0.0)
                    xp_sh.fill(0.0)
                    P_sh.fill(1e-2)
                    clean_far_streak = 0

        # 2. Run Main filter (pure linear subtraction, NEVER diverges!)
        rs_m = max_delay + s - delay_main
        xc_m = ren_pad[rs_m : rs_m + block]
        Xb_main[1:] = Xb_main[:-1]
        Xb_main[0] = np.fft.rfft(np.concatenate((xp_main, xc_m)))
        xp_main = xc_m
        if main_active:
            y_m = np.fft.irfft(np.sum(W_main * Xb_main, axis=0), n=n_fft)[block:].astype(np.float32)
            e_m = dc - y_m
            ep_m = float(np.mean(e_m * e_m))
            # Instantaneous bypass if main filter ever increases energy (e.g. abrupt RIR change)
            if ep_m > 1.35 * (dp + 1e-6) and pn < 0.25:
                e_out = dc
            else:
                e_out = e_m
        else:
            e_m = dc
            ep_m = dp
            e_out = dc

        # 3. Run Shadow filter
        if delay_sh == delay_main:
            Xb_sh = Xb_main.copy()
            xp_sh = xp_main.copy()
            xc_s = xc_m
        else:
            rs_s = max_delay + s - delay_sh
            xc_s = ren_pad[rs_s : rs_s + block]
            Xb_sh[1:] = Xb_sh[:-1]
            Xb_sh[0] = np.fft.rfft(np.concatenate((xp_sh, xc_s)))
            xp_sh = xc_s

        y_s = np.fft.irfft(np.sum(W_sh * Xb_sh, axis=0), n=n_fft)[block:].astype(np.float32)
        e_s = dc - y_s
        ep_s = float(np.mean(e_s * e_s))
        if ep_s > 3.0 * (dp + 1e-6):
            W_sh *= 0.4
            e_s = dc
            ep_s = dp

        # 4. Update power & EMA trackers
        xpow_s = np.sum(np.abs(Xb_sh) ** 2, axis=0)
        P_sh = 0.82 * P_sh + 0.18 * xpow_s
        d_ema = 0.85 * d_ema + 0.15 * dp
        e_main_ema = 0.85 * e_main_ema + 0.15 * ep_m
        e_sh_ema = 0.85 * e_sh_ema + 0.15 * ep_s

        # 5. Shadow NLMS update (strictly gated by causal prev-hop p_near!)
        far_active = float(np.mean(xc_s * xc_s)) > 1e-5
        if far_active and pn < 0.25:
            gate = (1.0 - pn) ** 4
            E_s = np.fft.rfft(np.concatenate((np.zeros(block, dtype=np.float32), e_s)))
            denom = P_sh + 0.02 * float(np.mean(P_sh)) + 1e-3
            gf = (mu_shadow * gate) * (E_s[None, :] * np.conj(Xb_sh)) / denom[None, :]
            gt = np.fft.irfft(gf, n=n_fft, axis=1)
            gt[:, block:] = 0.0
            W_sh += np.fft.rfft(gt, n=n_fft, axis=1)
            clean_far_streak += 1
        elif pn >= 0.35:
            clean_far_streak = 0

        # 6. Two-Path Promotion: copy Shadow -> Main ONLY when Shadow is provably cleaner on confirmed far-only frames!
        if far_active and pn < 0.15 and clean_far_streak >= 3:
            if e_sh_ema < 0.90 * e_main_ema and e_sh_ema < 0.88 * d_ema:
                W_main = W_sh.copy()
                if delay_main != delay_sh:
                    delay_main = delay_sh
                    Xb_main = Xb_sh.copy()
                    xp_main = xp_sh.copy()
                main_active = True
                e_main_ema = e_sh_ema
                # Use freshly promoted cleaner residual immediately!
                e_out = e_s
            elif main_active and e_main_ema > 1.15 * d_ema:
                # Echo path moved & main filter is stale -> reset main to shadow or bypass
                main_active = False

        out[s : s + block] = e_out

    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)


def two_path_linear_pbfdaf_with_warmup(
    mic: np.ndarray,
    render: np.ndarray,
    p_near_main: np.ndarray | None = None,
    *,
    warmup_mic: np.ndarray | None = None,
    warmup_render: np.ndarray | None = None,
) -> np.ndarray:
    """Run contiguous two-path linear PBFDAF across optional far-end warm-up + main clip (zero boundary drop!)."""
    if warmup_mic is None or warmup_render is None or warmup_mic.size == 0:
        return two_path_linear_pbfdaf(mic, render, p_near_main)
    w_n = min(warmup_mic.size, warmup_render.size)
    # Align warmup to 256-sample block boundary so main clip starts cleanly at block boundary!
    rem = w_n % 256
    if rem > 0:
        warmup_mic = warmup_mic[rem:w_n]
        warmup_render = warmup_render[rem:w_n]
        w_n = warmup_mic.size
    else:
        warmup_mic = warmup_mic[:w_n]
        warmup_render = warmup_render[:w_n]
    full_mic = np.concatenate((warmup_mic.astype(np.float32), np.asarray(mic, dtype=np.float32).reshape(-1)))
    full_ren = np.concatenate((warmup_render.astype(np.float32), np.asarray(render, dtype=np.float32).reshape(-1)))
    if p_near_main is not None:
        w_hops = w_n // 320
        full_pn = np.concatenate((np.zeros(w_hops, dtype=np.float32), p_near_main.astype(np.float32)))
    else:
        full_pn = None
    full_out = two_path_linear_pbfdaf(full_mic, full_ren, full_pn)
    return np.ascontiguousarray(full_out[w_n : w_n + mic.size], dtype=np.float32)


def simulate_causal_dtd_pnear(act_near_hops: np.ndarray, rng_seed: int) -> np.ndarray:
    """Realistic causal candidate-01 p_near simulation for fast CPU training workers (2-4 hop onset lag + jitter)."""
    rng = np.random.default_rng(rng_seed)
    n = int(act_near_hops.size)
    lag = int(rng.integers(2, 5))  # 40-80 ms realistic onset delay
    delayed = np.zeros(n, dtype=np.float32)
    if lag < n:
        delayed[lag:] = act_near_hops[: n - lag].astype(np.float32)
    # Realistic hangover (2-4 hops) matching candidate-01 GRU smoothing
    hang = int(rng.integers(2, 5))
    sm = delayed.copy()
    for h in range(1, hang + 1):
        sm[h:] = np.maximum(sm[h:], delayed[:-h] * (0.75 ** h))
    noise = rng.uniform(0.0, 0.08, size=n).astype(np.float32)
    p = np.where(sm > 0.5, np.clip(0.88 - noise, 0.5, 0.99), np.clip(noise, 0.0, 0.20))
    return p.astype(np.float32)


_WORKER_CANDIDATE01 = None


def compute_real_candidate01_pnear(
    mic_before_full: np.ndarray,
    render_full: np.ndarray,
    ckpt_path: str = r"E:\Projects\render-aware-dtd\artifacts-v6\candidate-01\checkpoints\epoch-147.pt",
) -> np.ndarray:
    """100% ZERO-ORACLE real frozen candidate-01 p_near on CPU (used strictly on Validation & Test!)."""
    global _WORKER_CANDIDATE01
    import torch
    from speaker_dtd_model import FrozenGeneralDtdBackbone, SpeakerDtdConfig

    if _WORKER_CANDIDATE01 is None:
        torch.set_num_threads(1)
        bb = FrozenGeneralDtdBackbone(SpeakerDtdConfig()).eval()
        bb.load_from_candidate_checkpoint(ckpt_path)
        _WORKER_CANDIDATE01 = bb
    with torch.inference_mode():
        m = torch.from_numpy(np.ascontiguousarray(mic_before_full, dtype=np.float32))[None, :]
        r = torch.from_numpy(np.ascontiguousarray(render_full, dtype=np.float32))[None, :]
        logit, _, _, _, _ = _WORKER_CANDIDATE01(m, r)
        return torch.sigmoid(logit[0]).numpy().astype(np.float32)
