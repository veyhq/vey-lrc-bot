"""Log-mel feature extraction (16 kHz, hop 160, 80 mels) for the v7 model.

Pure numpy feature extraction from already-decoded 16-bit PCM. This module
performs no downloading, no network access and no format probing: callers
supply decoded PCM bytes or a 16 kHz WAV file they already hold.
"""

from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

from .errors import AudioError

TARGET_SAMPLE_RATE = 16000


def extract_log_mel_from_pcm(
    raw_pcm_s16le: bytes,
    *,
    sr: int = TARGET_SAMPLE_RATE,
    n_channels: int = 1,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    block_frames: int = 4096,
) -> dict[str, np.ndarray]:
    """Compute float16 log-mel & frame RMS from raw PCM16 bytes in L3-cache-friendly blocks."""

    pcm = np.frombuffer(raw_pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    if len(pcm) < n_fft:
        pcm = np.pad(pcm, (0, n_fft - len(pcm)))

    num_frames = 1 + (len(pcm) - n_fft) // hop_length
    stride = pcm.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        pcm,
        shape=(num_frames, n_fft),
        strides=(hop_length * stride, stride),
    )
    window = _hann_window(n_fft)
    fb = _mel_filterbank(sr, n_fft, n_mels).T

    log_mel = np.empty((num_frames, n_mels), dtype=np.float16)
    rms = np.empty((num_frames,), dtype=np.float16)

    for start in range(0, num_frames, block_frames):
        end = min(num_frames, start + block_frames)
        chunk = frames[start:end]
        spec = np.fft.rfft(chunk * window, axis=1)
        power = spec.real * spec.real + spec.imag * spec.imag
        mel = np.maximum(power @ fb, 1e-10)
        log_mel[start:end] = np.log(mel).astype(np.float16)
        rms[start:end] = np.sqrt(np.mean(chunk * chunk, axis=1) + 1e-12).astype(np.float16)

    del pcm, frames
    return {
        "log_mel": log_mel,
        "rms": rms,
        "sample_rate": np.array([sr], dtype=np.int32),
        "hop_length": np.array([hop_length], dtype=np.int32),
    }


def extract_log_mel_features(
    wav_16k_path: Path,
    *,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
) -> dict[str, np.ndarray]:
    """Compute compact float16 log-mel spectrogram & frame RMS directly from 16k WAV."""

    with wave.open(str(wav_16k_path), "rb") as w:
        sr = w.getframerate()
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        raw = w.readframes(w.getnframes())

    if sampwidth != 2:
        raise AudioError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")
    feats = extract_log_mel_from_pcm(
        raw,
        sr=sr,
        n_channels=n_channels,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    del raw
    return feats


@lru_cache(maxsize=8)
def _hann_window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft).astype(np.float32)


@lru_cache(maxsize=16)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or (sr / 2.0)

    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float32) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            for k in range(max(0, f_left), min(fb.shape[1], f_center)):
                fb[m - 1, k] = (k - f_left) / (f_center - f_left)
        if f_right > f_center:
            for k in range(max(0, f_center), min(fb.shape[1], f_right)):
                fb[m - 1, k] = (f_right - k) / (f_right - f_center)
    return fb


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
