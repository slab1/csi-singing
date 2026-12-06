"""F0 track -> note events (STIR NoteEvent) -> phrases in the `run_manifest` format.

The quantized notes are a view for alignment and synthesis; the original F0 contour stays the
source of truth (STIR keeps both). Segmentation is rule-based: voiced runs are split where the
pitch moves away from the running median by more than `jump_cents` for `confirm_s`, so vibrato
inside the threshold does not split a note. Tune the parameters on your own pilot songs.
"""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
import numpy as np
from csi import __version__
from csi.mlce import beat_weight


def hz_to_midi(f):
    return 69.0 + 12.0 * np.log2(np.asarray(f, float) / 440.0)


def _median_smooth(v, k):
    if k <= 1 or len(v) < k:
        return v
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    return np.array([np.median(vp[i:i + k]) for i in range(len(v))])


def _vibrato(contour, hop):
    """contour: pitch in semitones for one note. Returns the STIR vibrato dict."""
    n = len(contour)
    if n * hop < 0.3:
        return {"detected": False}
    t = np.arange(n)
    x = contour - np.polyval(np.polyfit(t, contour, 1), t)       # remove drift
    if np.std(x) < 1e-6:
        return {"detected": False}
    ac = np.correlate(x, x, "full")[n - 1:]
    ac = ac / ac[0]
    lo, hi = int(round(1 / (8.5 * hop))), int(round(1 / (4.0 * hop)))
    hi = min(hi, n - 2)
    if hi <= lo + 1:
        return {"detected": False}
    k = lo + int(np.argmax(ac[lo:hi + 1]))
    if k <= lo or k >= hi or ac[k] < 0.4 or not (ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]):
        return {"detected": False}
    den = ac[k - 1] - 2 * ac[k] + ac[k + 1]
    kk = k + (0.5 * (ac[k - 1] - ac[k + 1]) / den if abs(den) > 1e-12 else 0.0)
    rate, depth = 1.0 / (kk * hop), float(np.sqrt(2) * np.std(x))   # peak amplitude of a sinusoid
    if depth < 0.15 or rate * n * hop < 2:
        return {"detected": False}
    return {"detected": True, "rate_hz": round(float(rate), 2), "depth_semitones": round(depth, 3)}


def segment_notes(track, jump_cents=80.0, confirm_s=0.04, min_note_s=0.08, max_gap_s=0.05, smooth=5,
                  min_conf=0.0):
    """Return a list of dicts {start, end, midi, confidence, vibrato} (times in seconds)."""
    hop = track.hop
    midi = np.where(track.voiced & (track.confidence >= min_conf), hz_to_midi(np.maximum(track.f0, 1e-9)), np.nan)
    voiced = ~np.isnan(midi)
    runs, i, n = [], 0, len(midi)
    while i < n:                                   # voiced runs, bridging gaps up to max_gap_s
        if not voiced[i]:
            i += 1
            continue
        j, gap = i, 0
        while j < n:
            if voiced[j]:
                gap = 0
            else:
                gap += 1
                if gap * hop > max_gap_s:
                    break
            j += 1
        end = j - gap
        runs.append((i, end))
        i = j
    confirm = max(2, int(round(confirm_s / hop)))
    notes = []
    for a, b in runs:
        idx = np.arange(a, b)
        idx = idx[voiced[a:b]]
        if idx.size == 0:
            continue
        v = _median_smooth(midi[idx], smooth)
        segs, cur, pend = [], [0], []
        for k in range(1, len(v)):
            ref = np.median(v[cur[-12:]]) if cur else v[k]
            if abs(v[k] - ref) * 100.0 > jump_cents:
                pend.append(k)
                if len(pend) >= confirm and np.std(v[pend]) < 0.5:
                    segs.append(cur)
                    cur, pend = list(pend), []
            else:
                cur.extend(pend + [k])
                pend = []
        cur.extend(pend)
        segs.append(cur)
        for s in segs:
            if not s:
                continue
            fr = idx[s]
            start, end = track.times[fr[0]] - hop / 2, track.times[fr[-1]] + hop / 2
            if end - start < min_note_s:
                continue
            contour = v[s]
            notes.append({"start": max(0.0, float(start)), "end": float(end), "midi": float(np.median(contour)),
                          "confidence": float(np.mean(track.confidence[fr])),
                          "vibrato": _vibrato(contour, hop)})
    return notes


def provenance(params, input_sha256=None, component="csi.f0.yin+csi.notes"):
    cfg = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    return {"provenance_id": "p_notes", "component": component, "version": __version__, "config_hash": cfg,
            "seed": None, "input_hashes": [input_sha256] if input_sha256 else [],
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def to_stir_notes(notes, prov_id="p_notes"):
    """Dicts matching the STIR v0.1 NoteEvent schema."""
    return [{"note_id": f"n{i:03d}", "start_seconds": round(n["start"], 4), "end_seconds": round(n["end"], 4),
             "pitch_midi": round(n["midi"], 3), "voiced": True, "confidence": round(min(1.0, max(0.0, n["confidence"])), 4),
             "vibrato": n["vibrato"], "provenance_id": prov_id} for i, n in enumerate(notes, 1)]


def split_phrases(notes, phrase_gap_s=0.6):
    """Group consecutive notes; a silence >= phrase_gap_s starts a new phrase."""
    phrases, cur = [], []
    for n in notes:
        if cur and n["start"] - cur[-1]["end"] >= phrase_gap_s:
            phrases.append(cur)
            cur = []
        cur.append(n)
    if cur:
        phrases.append(cur)
    return phrases


def manifest_items(notes, tempo_bpm=None, downbeat_s=0.0, beats_per_bar=4, phrase_gap_s=0.6, id_prefix="p", lang="es"):
    """One run_manifest item per phrase (times relative to the phrase start). `lang` is the TARGET
    language; add `src`, `src_lang`, `candidates` etc. before running csi-gen / csi-run. Beat weights come
    from absolute time vs the tempo grid (downbeat_s = time of a bar start); without a tempo they are 0.5."""
    out = []
    for k, ph in enumerate(split_phrases(notes, phrase_gap_s), 1):
        t0 = ph[0]["start"]
        items = []
        for n in ph:
            w = 0.5 if not tempo_bpm else beat_weight(max(n["start"] - downbeat_s, 0.0), tempo_bpm, beats_per_bar)
            item = {"start": round(n["start"] - t0, 4), "end": round(n["end"] - t0, 4), "beat_weight": w}
            if "midi" in n and n["midi"] is not None:
                item["pitch_midi"] = round(float(n["midi"]), 2)
            items.append(item)
        out.append({"id": f"{id_prefix}{k:03d}", "lang": lang, "phrase_start_seconds": round(t0, 4), "notes": items})
    return out
