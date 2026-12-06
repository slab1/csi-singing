"""Synthetic singing for tests: harmonic tones with a known F0 contour."""
import numpy as np


def synth(notes, sr=16000, vibrato=None, harmonics=(1.0, 0.5, 0.3, 0.2, 0.1), tail=0.2):
    """notes: [(start_s, end_s, midi)]. vibrato: (rate_hz, depth_semitones_peak) applied to every note.
    Returns (signal, f_true_hz, amp) at sample resolution (f_true is 0 where silent)."""
    n = int((max(e for _, e, _ in notes) + tail) * sr)
    t = np.arange(n) / sr
    f, amp = np.zeros(n), np.zeros(n)
    for s, e, m in notes:
        i, j = int(s * sr), int(e * sr)
        tt = t[i:j] - s
        vib = 0.0 if vibrato is None else vibrato[1] * np.sin(2 * np.pi * vibrato[0] * tt)
        f[i:j] = 440.0 * 2 ** ((m - 69 + vib) / 12)
        amp[i:j] = np.minimum(1.0, np.minimum(tt / 0.02, (e - s - tt) / 0.02))
    phase = 2 * np.pi * np.cumsum(f) / sr
    x = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(harmonics)) * amp
    return (0.5 * x / max(np.abs(x).max(), 1e-9)).astype(np.float32), f, amp


def truth_track(f_true, amp, sr, hop_s=0.01):
    """Reference F0 at frame times (0 where the voice is silent)."""
    times = np.arange(int(len(f_true) / sr / hop_s) + 1) * hop_s
    idx = np.minimum((times * sr).astype(int), len(f_true) - 1)
    return times, np.where(amp[idx] > 0.3, f_true[idx], 0.0)


def add_noise(x, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    p = np.mean(x.astype(float) ** 2)
    return (x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x))).astype(np.float32)
