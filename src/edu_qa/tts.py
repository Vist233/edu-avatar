"""Pluggable TTS backend with default adapter reusing Vist233/tiny-zh-tts (<1 MiB ONNX)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import sys
import threading
import wave


@dataclass(frozen=True)
class TTSResult:
    wav_bytes: bytes
    sample_rate: int
    duration_sec: float
    elapsed_sec: float
    backend: str


def _float32_to_wav_bytes(samples, sample_rate: int = 24000) -> bytes:
    """Convert a 1D numpy float32 array in [-1, 1] to 16-bit PCM WAV bytes without soundfile."""
    import numpy as np

    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


class TinyZhTTSAdapter:
    """Wraps local Vist233/tiny-zh-tts ONNX INT8 model (24 kHz, ~377x RT on 1 CPU core)."""

    SAMPLE_RATE = 24000

    def __init__(self, repo_dir: str | Path | None = None, threads: int = 2) -> None:
        default_dir = Path(__file__).resolve().parents[3] / "tiny-zh-tts"
        self.repo_dir = Path(repo_dir or os.environ.get("TINY_ZH_TTS_DIR") or default_dir)
        self.models_dir = self.repo_dir / "models"
        self.threads = threads
        self._tts = None
        self._load_lock = threading.Lock()

    def is_available(self) -> bool:
        return (self.models_dir / "decoder_int8.onnx").is_file() and (
            self.repo_dir / "tiny_zh_tts" / "infer.py"
        ).is_file()

    def _ensure_loaded(self) -> None:
        if self._tts is not None:
            return
        with self._load_lock:
            if self._tts is not None:
                return
            if not self.is_available():
                raise FileNotFoundError(
                    f"tiny-zh-tts not found at {self.repo_dir}. "
                    "Set TINY_ZH_TTS_DIR or clone https://github.com/Vist233/tiny-zh-tts."
                )
            import importlib.util
            import types

            pkg_name = "_tiny_zh_tts_runtime"
            if f"{pkg_name}.infer" not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = [str(self.repo_dir / "tiny_zh_tts")]
                sys.modules[pkg_name] = pkg

                for sub in ("frontend", "infer"):
                    mod_name = f"{pkg_name}.{sub}"
                    spec = importlib.util.spec_from_file_location(
                        mod_name,
                        self.repo_dir / "tiny_zh_tts" / f"{sub}.py",
                    )
                    assert spec is not None and spec.loader is not None
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = mod
                    spec.loader.exec_module(mod)

            infer_mod = sys.modules[f"{pkg_name}.infer"]
            self._tts = infer_mod.TinyZhTTSOnnx(str(self.models_dir), use_int8=True, threads=self.threads)

    def synthesize(self, text: str) -> TTSResult:
        self._ensure_loaded()
        assert self._tts is not None
        wav, elapsed = self._tts.synth(text)
        wav_bytes = _float32_to_wav_bytes(wav, self.SAMPLE_RATE)
        duration = len(wav) / float(self.SAMPLE_RATE)
        return TTSResult(
            wav_bytes=wav_bytes,
            sample_rate=self.SAMPLE_RATE,
            duration_sec=round(duration, 3),
            elapsed_sec=round(float(elapsed), 4),
            backend="tiny-zh-tts-int8",
        )

    def synthesize_to_file(self, text: str, output_path: str | Path) -> TTSResult:
        res = self.synthesize(text)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(res.wav_bytes)
        return res
