from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

DEFAULT_WEBRTC_APM_DLL = Path(
    r"E:\Projects\voicebox\src\Components\VoiceBox.APM.WebRtc\runtimes\win-x64\native\webrtc-apm.dll"
)
DEFAULT_NEURAL_ECHO_MODEL = Path(
    r"E:\Projects\voicebox\src\Components\VoiceBox.APM.WebRtc\runtimes\models\aec\webrtc\v20260212\model.tflite"
)
EXPECTED_ABI_VERSION = 4
BLOCK_SAMPLES = 160  # 10 ms @ 16 kHz


class _ApmConfig(ctypes.Structure):
    _fields_ = [
        ("StructSize", ctypes.c_uint32),
        ("SampleRate", ctypes.c_int32),
        ("NumChannels", ctypes.c_int32),
        ("EnableHighPassFilter", ctypes.c_int32),
        ("EnableEchoCanceller", ctypes.c_int32),
        ("EnableNoiseSuppression", ctypes.c_int32),
        ("NsLevel", ctypes.c_int32),
        ("EnableAgc2", ctypes.c_int32),
        ("Agc2AdaptiveDigital", ctypes.c_int32),
        ("StreamDelayMs", ctypes.c_int32),
        ("DtEnrThreshold", ctypes.c_float),
        ("DtEnrExitThreshold", ctypes.c_float),
        ("DtSnrThreshold", ctypes.c_float),
        ("EpNearendLen", ctypes.c_float),
    ]


class _ApmStats(ctypes.Structure):
    _fields_ = [
        ("HasEchoReturnLoss", ctypes.c_int32),
        ("EchoReturnLoss", ctypes.c_double),
        ("HasEchoReturnLossEnhancement", ctypes.c_int32),
        ("EchoReturnLossEnhancement", ctypes.c_double),
        ("HasDelayMs", ctypes.c_int32),
        ("DelayMs", ctypes.c_int32),
        ("HasDelayMedianMs", ctypes.c_int32),
        ("DelayMedianMs", ctypes.c_int32),
        ("HasResidualEchoLikelihood", ctypes.c_int32),
        ("ResidualEchoLikelihood", ctypes.c_double),
        ("HasResidualEchoLikelihoodRecentMax", ctypes.c_int32),
        ("ResidualEchoLikelihoodRecentMax", ctypes.c_double),
        ("HasDivergentFilterFraction", ctypes.c_int32),
        ("DivergentFilterFraction", ctypes.c_double),
    ]


_DLL_CACHE: dict[str, ctypes.CDLL] = {}
_NEURAL_MODEL_BYTES: bytes | None = None


def _load_apm_dll(dll_path: Path = DEFAULT_WEBRTC_APM_DLL) -> ctypes.CDLL:
    key = str(dll_path)
    lib = _DLL_CACHE.get(key)
    if lib is not None:
        return lib
    if not dll_path.exists():
        raise FileNotFoundError(f"webrtc-apm.dll not found at {dll_path}")
    lib = ctypes.CDLL(key)
    lib.apm_abi_version.restype = ctypes.c_int
    lib.apm_abi_version.argtypes = []
    abi = int(lib.apm_abi_version())
    if abi != EXPECTED_ABI_VERSION:
        raise RuntimeError(f"webrtc-apm ABI mismatch: got {abi}, expected {EXPECTED_ABI_VERSION}")

    lib.apm_create.restype = ctypes.c_int
    lib.apm_create.argtypes = [ctypes.POINTER(_ApmConfig), ctypes.POINTER(ctypes.c_void_p)]

    lib.apm_create_with_neural_residual_echo_model.restype = ctypes.c_int
    lib.apm_create_with_neural_residual_echo_model.argtypes = [
        ctypes.POINTER(_ApmConfig),
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]

    lib.apm_destroy.restype = None
    lib.apm_destroy.argtypes = [ctypes.c_void_p]

    lib.apm_reset.restype = ctypes.c_int
    lib.apm_reset.argtypes = [ctypes.c_void_p]

    lib.apm_process_reverse.restype = ctypes.c_int
    lib.apm_process_reverse.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.c_int, ctypes.c_int]

    lib.apm_process_capture.restype = ctypes.c_int
    lib.apm_process_capture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.c_int, ctypes.c_int]

    lib.apm_get_stats.restype = ctypes.c_int
    lib.apm_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ApmStats)]

    _DLL_CACHE[key] = lib
    return lib


class WebRtcApmProcessor:
    """Direct ctypes wrapper around shipping VoiceBox WebRTC M151 APM (HPF + AEC3 + NS + optional Neural Residual Echo).

    Matches shipping Plan01/EndToEndEvaluator WebRtcApmOptions bit-for-bit at 16 kHz mono 10 ms blocks!
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        enable_hpf: bool = True,
        enable_aec: bool = True,
        enable_ns: bool = True,
        ns_level: int = 2,  # High (shipping default)
        enable_agc2: bool = False,
        enable_neural_residual_echo: bool = False,
        dt_enr_threshold: float = 0.25,
        dt_enr_exit_threshold: float = 10.0,
        dt_snr_threshold: float = 30.0,
        ep_nearend_len: float = 0.83,
        dll_path: Path = DEFAULT_WEBRTC_APM_DLL,
        neural_model_path: Path = DEFAULT_NEURAL_ECHO_MODEL,
    ):
        self._lib = _load_apm_dll(dll_path)
        self._block = sample_rate // 100
        self._cfg = _ApmConfig(
            StructSize=ctypes.sizeof(_ApmConfig),
            SampleRate=int(sample_rate),
            NumChannels=1,
            EnableHighPassFilter=1 if enable_hpf else 0,
            EnableEchoCanceller=1 if enable_aec else 0,
            EnableNoiseSuppression=1 if enable_ns else 0,
            NsLevel=int(ns_level),
            EnableAgc2=1 if enable_agc2 else 0,
            Agc2AdaptiveDigital=0,
            StreamDelayMs=0,
            DtEnrThreshold=float(dt_enr_threshold),
            DtEnrExitThreshold=float(dt_enr_exit_threshold),
            DtSnrThreshold=float(dt_snr_threshold),
            EpNearendLen=float(ep_nearend_len),
        )
        self._use_neural = bool(enable_neural_residual_echo)
        self._model_path = neural_model_path
        self._handle = ctypes.c_void_p(0)
        self._create_handle()

    def _create_handle(self) -> None:
        global _NEURAL_MODEL_BYTES
        handle = ctypes.c_void_p(0)
        if self._use_neural:
            if _NEURAL_MODEL_BYTES is None:
                _NEURAL_MODEL_BYTES = self._model_path.read_bytes()
            rc = self._lib.apm_create_with_neural_residual_echo_model(
                ctypes.byref(self._cfg),
                _NEURAL_MODEL_BYTES,
                len(_NEURAL_MODEL_BYTES),
                ctypes.byref(handle),
            )
        else:
            rc = self._lib.apm_create(ctypes.byref(self._cfg), ctypes.byref(handle))
        if rc != 0 or not handle.value:
            raise RuntimeError(f"Failed to create WebRTC APM handle (rc={rc})")
        self._handle = handle

    def reset(self) -> None:
        if self._handle.value:
            # Recreate fresh handle matching WebRtcApmService.Reset() so AEC3 delay & filter state reset 100% cleanly
            old = self._handle
            self._handle = ctypes.c_void_p(0)
            self._lib.apm_destroy(old)
            self._create_handle()

    def process(self, capture: np.ndarray, render: np.ndarray, *, reset_before: bool = True) -> np.ndarray:
        """Process aligned 1D float32 (capture, render) in 10ms blocks and return sample-aligned CaptureAfterAec."""
        if reset_before:
            self.reset()
        cap = np.ascontiguousarray(capture, dtype=np.float32).reshape(-1)
        ren = np.ascontiguousarray(render, dtype=np.float32).reshape(-1)
        n = min(cap.size, ren.size)
        out = cap.copy()
        blk = self._block
        n_blocks = n // blk
        if n_blocks <= 0:
            return out

        ren_buf = np.empty(blk, dtype=np.float32)
        cap_buf = np.empty(blk, dtype=np.float32)
        ren_ptr = ren_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cap_ptr = cap_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ren_arr = (ctypes.POINTER(ctypes.c_float) * 1)(ren_ptr)
        cap_arr = (ctypes.POINTER(ctypes.c_float) * 1)(cap_ptr)

        h = self._handle
        proc_rev = self._lib.apm_process_reverse
        proc_cap = self._lib.apm_process_capture

        for b in range(n_blocks):
            s = b * blk
            e = s + blk
            ren_buf[:] = ren[s:e]
            cap_buf[:] = cap[s:e]
            rc_r = proc_rev(h, ren_arr, 1, blk)
            rc_c = proc_cap(h, cap_arr, 1, blk)
            if rc_r == 0 and rc_c == 0:
                out[s:e] = cap_buf
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)

    def get_stats(self) -> dict[str, float | int | bool]:
        st = _ApmStats()
        rc = self._lib.apm_get_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            return {}
        return {
            "has_erl": bool(st.HasEchoReturnLoss),
            "erl_db": float(st.EchoReturnLoss),
            "has_erle": bool(st.HasEchoReturnLossEnhancement),
            "erle_db": float(st.EchoReturnLossEnhancement),
            "has_delay": bool(st.HasDelayMs),
            "delay_ms": int(st.DelayMs),
            "residual_echo_likelihood": float(st.ResidualEchoLikelihood),
            "divergent_filter_fraction": float(st.DivergentFilterFraction),
        }

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._lib.apm_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def process_with_warmup(
        self,
        capture: np.ndarray,
        render: np.ndarray,
        warmup_capture: np.ndarray | None = None,
        warmup_render: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reset APM, run ONE contiguous stream across (warmup + main) with zero block-boundary drops, return main output."""
        if warmup_capture is None or warmup_render is None or warmup_capture.size == 0:
            return self.process(capture, render, reset_before=True)
        w_n = min(warmup_capture.size, warmup_render.size)
        # Align warmup prefix to exact 10ms block boundary by left-trimming at most 159 samples (keeps t=0 seamless!)
        rem = w_n % self._block
        if rem > 0:
            warmup_capture = warmup_capture[rem:w_n]
            warmup_render = warmup_render[rem:w_n]
            w_n = warmup_capture.size
        else:
            warmup_capture = warmup_capture[:w_n]
            warmup_render = warmup_render[:w_n]
        full_cap = np.concatenate((warmup_capture, np.asarray(capture, dtype=np.float32).reshape(-1)))
        full_ren = np.concatenate((warmup_render, np.asarray(render, dtype=np.float32).reshape(-1)))
        full_out = self.process(full_cap, full_ren, reset_before=True)
        return np.ascontiguousarray(full_out[w_n : w_n + capture.size], dtype=np.float32)

    def __del__(self) -> None:
        self.close()


_WORKER_APM_CACHE: dict[str, WebRtcApmProcessor] = {}


def get_worker_apm(profile: str = "shipping_ns_high") -> WebRtcApmProcessor:
    """Process-local cached WebRTC APM matching shipping VoiceBox plans (safe under Windows DataLoader spawn)."""
    proc = _WORKER_APM_CACHE.get(profile)
    if proc is not None:
        return proc
    if profile == "shipping_ns_high":
        proc = WebRtcApmProcessor(enable_hpf=True, enable_aec=True, enable_ns=True, ns_level=2, enable_agc2=False, enable_neural_residual_echo=False)
    elif profile == "shipping_ns_neural":
        proc = WebRtcApmProcessor(enable_hpf=True, enable_aec=True, enable_ns=True, ns_level=2, enable_agc2=False, enable_neural_residual_echo=True)
    elif profile == "aec3_only":
        proc = WebRtcApmProcessor(enable_hpf=True, enable_aec=True, enable_ns=False, enable_agc2=False, enable_neural_residual_echo=False)
    else:
        raise ValueError(f"Unknown WebRTC APM profile: {profile}")
    _WORKER_APM_CACHE[profile] = proc
    return proc
