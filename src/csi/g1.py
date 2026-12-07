"""Phase 0 gate G1 harness: render phrases with candidate synthesizers, score with ASR + F0, write the
clips table that `csi-phase0 g1` reads. Synthesizers and ASR are plugged in as callables
("package.module:function" or "path/to/file.py:function"); nothing here knows any specific model.

  synth(text, notes, out_wav_path) -> None   # must write a mono wav; notes = STIR-style dicts
  asr(wav_path) -> str                       # transcript

Items: JSON list of {clip_id, text, notes:[{start_seconds,end_seconds,pitch_midi}], ref_wav?}.
Arm REF uses each item's real recording (ref_wav) through ASR only; synth arms also get an F0 error
(median |cents| of YIN on the render vs the note contour). Intelligibility ratings come from humans
(csi-phase0 g1 --ratings). Untested with any real synthesizer or ASR."""
from __future__ import annotations
import argparse, csv, importlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
from .audio import load_wav
from .f0 import yin_f0
from .metrics import cer, f0_metrics


def load_callable(spec):
    mod, _, fn = spec.rpartition(":")
    if not mod or not fn:
        raise ValueError(f"bad callable spec {spec!r}; expected module:function or file.py:function")
    if mod.endswith(".py"):
        s = importlib.util.spec_from_file_location(Path(mod).stem, mod)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    return getattr(m, fn)


_WHISPER = {}


def faster_whisper_asr(wav_path):
    """Ready-made `--asr csi.g1:faster_whisper_asr` callable (needs `pip install faster-whisper`).

    Config via env: CSI_WHISPER_MODEL (size name or local model directory; default "base"; sizes are downloaded
    from Hugging Face, so offline machines must point this at a local directory), CSI_ASR_LANG (e.g. "es"; default
    auto-detect), CSI_DEVICE (default "cpu"). Singing is harder for ASR than speech: treat CER as a relative
    comparison across arms, always including the REF arm (real recordings), never as an absolute score."""
    import os
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ImportError("faster-whisper is not installed: pip install faster-whisper") from e
    name, dev = os.environ.get("CSI_WHISPER_MODEL", "base"), os.environ.get("CSI_DEVICE", "cpu")
    key = (name, dev)
    if key not in _WHISPER:
        _WHISPER[key] = WhisperModel(name, device=dev, compute_type="float16" if dev.startswith("cuda") else "int8")
    segs, _info = _WHISPER[key].transcribe(str(wav_path), language=os.environ.get("CSI_ASR_LANG") or None, beam_size=5)
    return " ".join(s.text.strip() for s in segs).strip()

def render_intelligibility(wav_path, text, lang=None, transcribe=None):
    """ASR error rates of a rendered clip against the text it should sing.

    Returns {"cer", "wer", "asr_method", "heard"} or None when no ASR backend is installed/configured
    (callers must treat None as "not measured", never as a pass). `transcribe` is injectable for tests and
    defaults to csi.transcription.transcribe_and_align."""
    if transcribe is None:
        from .transcription import transcribe_and_align as transcribe
    tr, _segs, method = transcribe(Path(wav_path), language=lang)
    if tr is None or method == "none":
        return None
    heard = tr.get("text", "")
    from .metrics import wer
    return {"cer": float(cer(text, heard)), "wer": float(wer(text, heard)), "asr_method": method, "heard": heard}


def contour(notes, times):
    f = np.zeros(len(times))
    for n in notes:
        sel = (times >= n["start_seconds"]) & (times < n["end_seconds"])
        f[sel] = 440.0 * 2 ** ((n["pitch_midi"] - 69) / 12)
    return f


def f0_error_cents(wav, notes, hop=0.01):
    x, sr = load_wav(wav, 16000)
    tr = yin_f0(x, sr, hop)
    ref = contour(notes, tr.times)
    m = f0_metrics(ref, tr.f0)
    v = m["median_abs_cents"]
    return None if v != v else float(v)


def run(items, synths, asr, out_dir, hop=0.01):
    """synths: {arm: callable}. Returns table rows [{arm, clip_id, cer, f0_cents, wav, error}]."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in items:
        if it.get("ref_wav"):
            rows.append(_one("REF", it, it["ref_wav"], asr, None, hop))
        for arm, syn in synths.items():
            wav = out_dir / f"{arm}__{it['clip_id']}.wav"
            try:
                syn(it["text"], it["notes"], str(wav))
            except Exception as e:  # a failed render is data, not a crash
                rows.append({"arm": arm, "clip_id": it["clip_id"], "cer": "", "f0_cents": "", "wav": "", "error": f"synth: {e}"})
                continue
            rows.append(_one(arm, it, str(wav), asr, it["notes"], hop))
    return rows


def _one(arm, it, wav, asr, notes, hop):
    row = {"arm": arm, "clip_id": it["clip_id"], "cer": "", "f0_cents": "", "wav": wav, "error": ""}
    try:
        row["cer"] = round(cer(it["text"], asr(wav)), 4)
        if notes:
            v = f0_error_cents(wav, notes, hop)
            row["f0_cents"] = "" if v is None else round(v, 2)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def write_table(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "clip_id", "cer", "f0_cents", "wav", "error"])
        w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render phrases with synthesizers, score with ASR + F0 -> G1 clips table")
    ap.add_argument("items"); ap.add_argument("--synth", action="append", default=[], metavar="ARM=SPEC")
    ap.add_argument("--asr", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        items = json.load(open(a.items))
        synths = {}
        for s in a.synth:
            arm, eq, spec = s.partition("=")
            if not eq or arm == "REF":
                raise ValueError(f"--synth expects ARM=SPEC with ARM != REF, got {s!r}")
            synths[arm] = load_callable(spec)
        if not synths and not any(i.get("ref_wav") for i in items):
            raise ValueError("nothing to do: give --synth arms and/or items with ref_wav")
        rows = run(items, synths, load_callable(a.asr), a.out_dir)
    except (ValueError, OSError, KeyError, ImportError, AttributeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    write_table(rows, a.out)
    bad = sum(1 for r in rows if r["error"])
    print(f"{len(rows)} clips ({bad} failed) -> {a.out}; next: csi-phase0 g1 {a.out} [--ratings r.csv]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
