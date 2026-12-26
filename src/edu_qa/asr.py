"""Lightweight pluggable backend ASR (SenseVoice INT8 ONNX via sherpa-onnx + optional Whisper HTTP API)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SENSEVOICE_DIR = REPO_ROOT / "models" / "asr" / "sense-voice-int8"
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB hard ceiling
MAX_AUDIO_DURATION_SEC = 60
MAX_DECODED_WAV_BYTES = MAX_AUDIO_DURATION_SEC * 16000 * 2 + 4096  # ~1.92 MB
MAX_SAMPLES = MAX_AUDIO_DURATION_SEC * 16000
ALLOWED_AUDIO_EXTS = {".wav", ".webm", ".ogg", ".mp4", ".m4a", ".mp3", ".flac"}


@dataclass(frozen=True)
class ASRResult:
    text: str
    backend: str
    elapsed_ms: float
    language: str = "zh"


def _decode_wav_fast(raw_bytes: bytes) -> tuple[np.ndarray, int] | None:
    """Fast path for 16-bit PCM WAV without spawning ffmpeg."""
    if not raw_bytes.startswith(b"RIFF"):
        return None
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sampwidth != 2 or sr not in (16000, 24000, 44100, 48000):
                return None
            max_in_frames = MAX_AUDIO_DURATION_SEC * sr
            frames = wf.readframes(min(nframes, max_in_frames))
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        if sr != 16000:
            target_len = min(MAX_SAMPLES, int(round(len(audio) * 16000.0 / sr)))
            if target_len <= 0:
                return np.zeros(0, dtype=np.float32), 16000
            x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return audio[:MAX_SAMPLES], 16000
    except Exception:
        return None


def _decode_audio_via_ffmpeg(raw_bytes: bytes, suffix: str = ".webm") -> tuple[np.ndarray, int]:
    """Convert browser MediaRecorder audio to 16 kHz mono float32 PCM with strict protocol/duration/size bounds."""
    if suffix not in ALLOWED_AUDIO_EXTS:
        raise ValueError(f"Unsupported audio extension: {suffix}")
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / f"in{suffix}"
        dst = Path(tmpdir) / "out.wav"
        src.write_bytes(raw_bytes)
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(src),
                "-t",
                str(MAX_AUDIO_DURATION_SEC),
                "-fs",
                str(MAX_DECODED_WAV_BYTES),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                "-acodec",
                "pcm_s16le",
                str(dst),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if r.returncode != 0 or not dst.is_file():
            raise ValueError("Invalid or undecodable audio payload")
        parsed = _decode_wav_fast(dst.read_bytes())
        if parsed is None:
            raise ValueError("Decoded WAV could not be parsed")
        return parsed


class ASRAdapter:
    """Thread-safe ASR adapter: prefers local SenseVoice INT8 ONNX, optionally falls back to remote Whisper API."""

    def __init__(
        self,
        model_dir: Path | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        api_model: str | None = None,
        num_threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir or os.environ.get("ASR_MODEL_DIR") or DEFAULT_SENSEVOICE_DIR)
        self.api_url = (api_url if api_url is not None else os.environ.get("ASR_API_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ASR_API_KEY", "")
        self.api_model = api_model or os.environ.get("ASR_MODEL") or "whisper-1"
        self.num_threads = max(1, int(num_threads))
        self._recognizer = None
        self._load_lock = threading.Lock()

    def _has_local_sensevoice(self) -> bool:
        return (
            (self.model_dir / "model.int8.onnx").is_file()
            and (self.model_dir / "tokens.txt").is_file()
        )

    def backend_name(self) -> str:
        if self._has_local_sensevoice():
            try:
                import sherpa_onnx  # noqa: F401
                return "sherpa-sensevoice-int8"
            except ImportError:
                pass
        if self.api_url:
            return f"remote-whisper:{self.api_model}"
        return "unavailable"

    def is_available(self) -> bool:
        return self.backend_name() != "unavailable"

    def _get_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            if self._recognizer is not None:
                return self._recognizer
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(self.model_dir / "model.int8.onnx"),
                tokens=str(self.model_dir / "tokens.txt"),
                num_threads=self.num_threads,
                use_itn=True,
                language="auto",
            )
            return self._recognizer

    def _transcribe_remote(self, raw_bytes: bytes, filename: str) -> ASRResult:
        t0 = time.perf_counter()
        boundary = f"----EduAvatarASR{uuid.uuid4().hex}"
        body = bytearray()
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode())
        body.extend(b"Content-Type: application/octet-stream\r\n\r\n")
        body.extend(raw_bytes)
        body.extend(b"\r\n")
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(b'Content-Disposition: form-data; name="model"\r\n\r\n')
        body.extend(self.api_model.encode("utf-8"))
        body.extend(f"\r\n--{boundary}--\r\n".encode())

        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url=f"{self.api_url}/audio/transcriptions",
            data=bytes(body),
            headers=headers,
            method="POST",
        )
        if "127.0.0.1" in self.api_url or "localhost" in self.api_url:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        else:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return ASRResult(
            text=str(payload.get("text", "")).strip(),
            backend=f"remote-whisper:{self.api_model}",
            elapsed_ms=elapsed_ms,
        )

    def transcribe_bytes(self, raw_bytes: bytes, filename: str = "audio.webm") -> ASRResult:
        if not raw_bytes:
            raise ValueError("Empty audio payload")
        if len(raw_bytes) > MAX_AUDIO_BYTES:
            raise ValueError(f"Audio payload exceeds {MAX_AUDIO_BYTES} bytes")

        suffix = Path(filename or "audio.webm").suffix.lower() or ".webm"
        if suffix not in ALLOWED_AUDIO_EXTS:
            raise ValueError(f"Unsupported audio extension: {suffix}")

        backend = self.backend_name()
        if backend == "unavailable":
            raise RuntimeError(
                "No ASR backend available (install sherpa-onnx + SenseVoice INT8 or set ASR_API_URL)"
            )

        if backend.startswith("remote-whisper"):
            return self._transcribe_remote(raw_bytes, filename=filename)

        t0 = time.perf_counter()
        parsed = _decode_wav_fast(raw_bytes)
        if parsed is None:
            parsed = _decode_audio_via_ffmpeg(raw_bytes, suffix=suffix)
        samples, sample_rate = parsed
        samples = samples[:MAX_SAMPLES]
        if len(samples) < 800:  # < 50ms of audio
            return ASRResult(text="", backend=backend, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1))

        recognizer = self._get_recognizer()
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)
        text = str(stream.result.text).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return ASRResult(text=text, backend=backend, elapsed_ms=elapsed_ms)
