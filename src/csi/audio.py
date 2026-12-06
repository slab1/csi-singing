"""Minimal audio I/O (WAV only; no extra dependencies beyond numpy/scipy).
Convert other formats first, e.g. `ffmpeg -i in.mp3 -ac 1 -ar 16000 out.wav`."""
from __future__ import annotations
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def load_wav(path, target_sr=None):
    """Return (mono float32 in [-1, 1], sample_rate). Multi-channel input is averaged."""
    sr, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if target_sr and target_sr != sr:
        x, sr = resample(x, sr, target_sr), target_sr
    return x, int(sr)


def resample(x, sr, target_sr):
    g = gcd(int(sr), int(target_sr))
    return resample_poly(x, int(target_sr) // g, int(sr) // g).astype(np.float32)


def write_wav(path, x, sr):
    """Write mono 16-bit PCM; clips to [-1, 1]."""
    y = np.clip(np.asarray(x, float), -1.0, 1.0)
    wavfile.write(path, int(sr), (y * 32767).astype(np.int16))
