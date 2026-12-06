"""Monophonic F0 tracking with YIN (de Cheveigne & Kawahara, 2002), numpy only.

This is a baseline for smoke tests and clean solo vocals. It is NOT a substitute for RMVPE/CREPE
on polyphonic or noisy material (Phase 0 gate G2 compares them). Run a stronger tracker
externally and import its output with `load_f0` (CSV with columns time_s,f0_hz[,confidence], or a
1-D .npy of Hz values with a known hop); everything downstream works on `F0Track`.
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
import numpy as np


@dataclass
class F0Track:
    times: np.ndarray        # frame centre times, seconds
    f0: np.ndarray           # Hz; 0 where unvoiced
    confidence: np.ndarray   # 0..1

    @property
    def hop(self):
        return float(np.median(np.diff(self.times))) if len(self.times) > 1 else 0.0

    @property
    def voiced(self):
        return self.f0 > 0


def _yin_frame(seg, w, tau_max, nfft):
    a = seg[:w]
    cs = np.concatenate(([0.0], np.cumsum(seg * seg)))
    taus = np.arange(tau_max + 1)
    e_tau = cs[taus + w] - cs[taus]
    cross = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(seg, nfft), nfft)[: tau_max + 1]
    d = float(np.dot(a, a)) + e_tau - 2.0 * cross
    d[0] = 0.0
    cm = np.ones(tau_max + 1)
    csum = np.cumsum(d[1:])
    cm[1:] = d[1:] * taus[1:] / np.maximum(csum, 1e-12)
    return cm


def yin_f0(x, sr, hop_s=0.01, fmin=65.0, fmax=1000.0, threshold=0.15, voicing=0.30, rms_gate=0.02):
    """Track F0 of a mono signal. A frame is voiced when its best normalized difference is below
    `voicing` and its energy is above `rms_gate` times the loudest frame's."""
    x = np.asarray(x, np.float64)
    tau_min, tau_max = max(2, int(sr / fmax)), int(sr / fmin)
    w = max(tau_max, int(0.025 * sr))
    nfft = 1 << int(np.ceil(np.log2(2 * w + tau_max + 1)))
    n_frames = int(len(x) / sr / hop_s) + 1
    times = np.arange(n_frames) * hop_s
    pad = w + tau_max
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + w + tau_max)])
    f0 = np.zeros(n_frames)
    conf = np.zeros(n_frames)
    rms = np.zeros(n_frames)
    for i, t in enumerate(times):
        s = int(round(t * sr)) - w // 2 + pad
        seg = xp[s: s + w + tau_max]
        rms[i] = np.sqrt(np.mean(seg[:w] ** 2))
        if rms[i] < 1e-8:
            continue
        cm = _yin_frame(seg, w, tau_max, nfft)
        tau, below = None, np.where(cm[tau_min: tau_max] < threshold)[0]
        if below.size:
            tau = tau_min + int(below[0])
            while tau + 1 < tau_max and cm[tau + 1] < cm[tau]:
                tau += 1
        else:
            tau = tau_min + int(np.argmin(cm[tau_min: tau_max]))
        c = 1.0 - float(cm[tau])
        if 1 <= tau < tau_max:                       # parabolic refinement
            den = cm[tau - 1] - 2 * cm[tau] + cm[tau + 1]
            if abs(den) > 1e-12:
                tau = tau + 0.5 * (cm[tau - 1] - cm[tau + 1]) / den
        f0[i], conf[i] = sr / tau, max(0.0, c)
    gate = rms < rms_gate * max(rms.max(), 1e-12)
    voiced = (conf > 1.0 - voicing) & ~gate & (f0 >= fmin) & (f0 <= fmax)
    return F0Track(times, np.where(voiced, f0, 0.0), np.where(voiced, conf, 0.0))


def save_f0_csv(track, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "f0_hz", "confidence"])
        for t, h, c in zip(track.times, track.f0, track.confidence):
            w.writerow([f"{t:.4f}", f"{h:.3f}", f"{c:.4f}"])


def load_f0(path, hop_s=None):
    """CSV (time_s,f0_hz[,confidence]; header optional) or .npy of Hz values (needs hop_s)."""
    path = str(path)
    if path.endswith(".npy"):
        if not hop_s:
            raise ValueError(".npy F0 files need hop_s (seconds per frame)")
        f0 = np.nan_to_num(np.load(path).astype(float).ravel())
        return F0Track(np.arange(len(f0)) * hop_s, f0, (f0 > 0).astype(float))
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            try:
                rows.append([float(v) for v in r[:3]])
            except ValueError:
                continue                       # header or malformed line
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    a = np.array([r + [np.nan] * (3 - len(r)) for r in rows])
    f0 = np.nan_to_num(a[:, 1])
    conf = np.where(np.isnan(a[:, 2]), (f0 > 0).astype(float), a[:, 2])
    return F0Track(a[:, 0], np.where(f0 > 0, f0, 0.0), conf)


def resample_track(track, ref_times, tol=None):
    """Nearest-frame values of `track` at `ref_times` (unvoiced when no frame lies within `tol`)."""
    tol = tol or max(track.hop, 1e-3)
    idx = np.clip(np.searchsorted(track.times, ref_times), 1, len(track.times) - 1)
    left, right = idx - 1, idx
    pick = np.where(np.abs(track.times[left] - ref_times) <= np.abs(track.times[right] - ref_times), left, right)
    ok = np.abs(track.times[pick] - ref_times) <= tol
    return F0Track(np.asarray(ref_times, float), np.where(ok, track.f0[pick], 0.0),
                   np.where(ok, track.confidence[pick], 0.0))


def extract_f0(audio_path, sr=16000, hop_s=0.01, tracker="auto"):
    """Extract F0 from `audio_path` using RMVPE/CREPE if configured, else baseline YIN.

    Returns (F0Track, sample_rate, tracker_name).
    External neural trackers can be wired via CSI_RMVPE_CMD or CSI_CREPE_CMD
    (formatting `{audio}` and `{out_csv}` -> columns time_s,f0_hz[,confidence]).
    """
    import os
    import subprocess
    from pathlib import Path
    from csi.audio import load_wav

    ap = Path(audio_path)
    cmd_map = {
        "rmvpe": os.environ.get("CSI_RMVPE_CMD"),
        "crepe": os.environ.get("CSI_CREPE_CMD"),
    }
    order = [tracker] if tracker in cmd_map else (["rmvpe", "crepe"] if tracker == "auto" else [])
    for name in order:
        tmpl = cmd_map.get(name)
        if tmpl:
            out_csv = ap.with_suffix(f".{name}.csv")
            subprocess.run(tmpl.format(audio=str(ap), out_csv=str(out_csv)), shell=True, check=True)
            return load_f0(out_csv, hop_s=hop_s), sr, name

    x, actual_sr = load_wav(str(ap), sr)
    return yin_f0(x, actual_sr, hop_s=hop_s), actual_sr, "yin"
