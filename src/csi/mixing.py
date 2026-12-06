"""Module 7 — Pause-aware vocal timing fit, loudness matching, and instrumental mixing."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from csi.audio import load_wav, write_wav


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def match_rms(vocal: np.ndarray, reference: np.ndarray, vocal_boost_db: float = 2.0) -> np.ndarray:
    """Scale `vocal` RMS relative to active frames of `reference` (+vocal_boost_db)."""
    ref_active = reference[np.abs(reference) > 1e-4]
    ref_rms = rms(ref_active) if ref_active.size else rms(reference)
    voc_active = vocal[np.abs(vocal) > 1e-4]
    voc_rms = rms(voc_active) if voc_active.size else rms(vocal)
    if ref_rms <= 1e-6 or voc_rms <= 1e-6:
        return vocal.astype(np.float32)
    target_rms = ref_rms * (10.0 ** (vocal_boost_db / 20.0))
    return (vocal * (target_rms / voc_rms)).astype(np.float32)


def pause_aware_time_fit(vocal: np.ndarray, sr: int, target_samples: int, silence_thresh: float = 1e-3,
                         min_silence_s: float = 0.08) -> np.ndarray:
    """Stretch or compress active voiced regions while keeping inter-phrase silence pauses intact."""
    if len(vocal) == target_samples or target_samples <= 0 or len(vocal) == 0:
        return vocal[:target_samples].astype(np.float32) if len(vocal) >= target_samples else np.pad(
            vocal.astype(np.float32), (0, target_samples - len(vocal))
        )

    min_sil = max(1, int(round(min_silence_s * sr)))
    silent = np.abs(vocal) <= silence_thresh
    # Find contiguous silent runs >= min_sil
    sil_runs: list[tuple[int, int]] = []
    i, n = 0, len(vocal)
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if j - i >= min_sil:
                sil_runs.append((i, j))
            i = j
        else:
            i += 1

    total_sil = sum(b - a for a, b in sil_runs)
    total_act = n - total_sil
    target_act = target_samples - total_sil
    if total_act <= 0 or target_act <= 0:
        # Fallback to uniform linear resampling
        idx = np.linspace(0, len(vocal) - 1, target_samples)
        return np.interp(idx, np.arange(len(vocal)), vocal).astype(np.float32)

    scale = target_act / total_act
    parts: list[np.ndarray] = []
    cur = 0
    for a, b in sil_runs:
        if a > cur:
            seg = vocal[cur:a]
            seg_t = max(1, int(round(len(seg) * scale)))
            parts.append(np.interp(np.linspace(0, len(seg) - 1, seg_t), np.arange(len(seg)), seg))
        parts.append(vocal[a:b])
        cur = b
    if cur < n:
        seg = vocal[cur:n]
        seg_t = max(1, int(round(len(seg) * scale)))
        parts.append(np.interp(np.linspace(0, len(seg) - 1, seg_t), np.arange(len(seg)), seg))

    out = np.concatenate(parts).astype(np.float32)
    if len(out) > target_samples:
        return out[:target_samples]
    if len(out) < target_samples:
        return np.pad(out, (0, target_samples - len(out)))
    return out


def mix_vocals_and_instrumental(
    vocal_wav: Path,
    instrumental_wav: Path | None,
    out_wav: Path,
    *,
    sr: int = 16000,
    vocal_boost_db: float = 2.0,
) -> Path:
    """Align rendered vocal to instrumental using pause-aware fit, match loudness, and soft-limit."""
    voc, _ = load_wav(str(vocal_wav), sr)
    if instrumental_wav is None or not instrumental_wav.exists():
        peak = float(np.max(np.abs(voc))) if voc.size else 0.0
        if peak > 0.98:
            voc = voc * (0.98 / peak)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        write_wav(str(out_wav), voc, sr)
        return out_wav

    inst, _ = load_wav(str(instrumental_wav), sr)
    voc_fit = pause_aware_time_fit(voc, sr, len(inst))
    voc_matched = match_rms(voc_fit, inst, vocal_boost_db=vocal_boost_db)
    mixed = 0.7 * inst + 0.9 * voc_matched
    # Soft tanh limiter to prevent digital clipping while preserving dynamics
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = np.tanh(mixed / peak * 1.2) * 0.95
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav(str(out_wav), mixed.astype(np.float32), sr)
    return out_wav
