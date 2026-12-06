"""MLCE v1: hard filters + scorers + ranking + escalation (non-learned).
Thresholds are INITIAL values; calibrate on the dev set (see Phase 2 plan)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from csi.syllables import analyze, count_syllables

DIMS = ["semantic", "singability", "phonetic", "prosody", "naturalness"]


@dataclass
class Note:
    start: float
    end: float
    beat_weight: float = 0.5  # 1.0 downbeat ... 0.25 off-beat

    @property
    def dur(self):
        return self.end - self.start


@dataclass
class PhraseSpec:
    notes: list
    lang: str                         # target language ("es" / "en")
    budget: int | None = None         # target syllable count (None = len(notes))
    allowed_melisma: int = 2          # extra notes beyond syllables we tolerate
    required_concepts: list = field(default_factory=list)  # lowercase tokens that must appear
    source_negated: bool = False

    def __post_init__(self):
        if self.budget is None:
            self.budget = len(self.notes)


def beat_weight(t, tempo_bpm=100.0, beats_per_bar=4):
    """4/4-style weights from absolute time (assumes bar starts at t=0)."""
    beat = (t * tempo_bpm / 60.0)
    pos = beat % beats_per_bar
    frac = pos - int(pos)
    if frac > 0.1:
        return 0.25
    b = int(round(pos)) % beats_per_bar
    return {0: 1.0, 2: 0.8}.get(b, 0.5)


def assign_notes(n_syl, notes):
    """Monotone contiguous assignment of syllables to notes. Extra notes extend
    the syllable they follow (melisma). Returns list of note-index lists, or None
    if more syllables than notes."""
    n = len(notes)
    if n_syl > n or n_syl == 0:
        return None
    base, extra = divmod(n, n_syl)
    out, k = [], 0
    for i in range(n_syl):
        take = base + (1 if i < extra else 0)
        out.append(list(range(k, k + take)))
        k += take
    return out


def _syls(text, lang):
    return [s for w in analyze(text, lang) for s in w]


# ---------------- hard filters ----------------
ES_CHARS = set("abcdefghijklmnñopqrstuvwxyzáéíóúü ',.¡!¿?-")
EN_CHARS = set("abcdefghijklmnopqrstuvwxyz ',.!?-")
ES_STOP = {"el", "la", "de", "que", "y", "en", "un", "una", "es", "no", "me", "te", "mi", "tu", "se", "por", "con", "lo"}
EN_STOP = {"the", "of", "and", "to", "a", "in", "is", "it", "you", "i", "my", "me", "that", "for", "on", "with"}
NEGATIONS = {"es": {"no", "nunca", "jamás", "nada", "ni"}, "en": {"not", "never", "no", "nothing", "don't", "can't"}}


def default_langid(text, lang):
    toks = text.lower().split()
    if not toks:
        return 0.0
    mine = ES_STOP if lang == "es" else EN_STOP
    other = EN_STOP if lang == "es" else ES_STOP
    m, o = sum(t in mine for t in toks), sum(t in other for t in toks)
    if o > m:
        return 0.05          # evidence for the wrong language
    if m > 0:
        return 0.95
    return 0.92 if o == 0 else 0.5  # no evidence either way: do not reject (crude stand-in for a real language-ID model)


def hard_filters(text, spec, langid=default_langid, min_langid=0.9):
    """Return list of rejection reasons (empty = passes)."""
    why = []
    chars = ES_CHARS if spec.lang == "es" else EN_CHARS
    if any(c not in chars and not c.isspace() for c in text.lower()):
        why.append("pronunciation:unmapped_characters")
    if langid(text, spec.lang) < min_langid:
        why.append("language:not_target")
    syl = _syls(text, spec.lang)
    n = len(syl)
    if not (spec.budget - 1 <= n <= spec.budget + 1):
        why.append(f"syllable_budget:{n}_vs_{spec.budget}")
    assign = assign_notes(n, spec.notes)
    if assign is None:
        why.append("timing:more_syllables_than_notes")
    else:
        for s, idxs in zip(syl, assign):
            dur = sum(spec.notes[i].dur for i in idxs)
            need = 0.03 * s.n_onset + 0.09 + 0.03 * s.n_coda
            if dur < need:
                why.append(f"timing:infeasible:{s.text}")
                break
        if n > len(spec.notes) + 0:  # defensive
            why.append("timing:overfull")
    toks = set(text.lower().replace(",", " ").replace(".", " ").split())
    missing = [c for c in spec.required_concepts if c.lower() not in toks]
    if missing:
        why.append("concept:missing:" + ",".join(missing))
    if spec.source_negated and not (toks & NEGATIONS.get(spec.lang, set())):
        why.append("concept:negation_dropped")
    return why


# ---------------- scorers (each -> (score in [0,1] or None, reasons)) ----------------
def score_singability(text, spec):
    syl = _syls(text, spec.lang)
    n, reasons = len(syl), []
    assign = assign_notes(n, spec.notes)
    if assign is None:
        return 0.0, ["more_syllables_than_notes"]
    budget_fit = max(0.0, 1 - abs(n - spec.budget) / max(spec.budget, 1))
    melisma = sum(len(a) - 1 for a in assign)
    mel_pen = max(0, melisma - spec.allowed_melisma) / max(len(spec.notes), 1)
    if mel_pen > 0:
        reasons.append(f"excess_melisma:{melisma}")
    tight = 0
    for s, idxs in zip(syl, assign):
        dur = sum(spec.notes[i].dur for i in idxs)
        if dur < 0.12 + 0.03 * (s.n_onset + s.n_coda):
            tight += 1
    tight_pen = tight / n
    if tight:
        reasons.append(f"tight_syllables:{tight}")
    score = max(0.0, 0.5 * budget_fit + 0.3 * (1 - min(1, mel_pen * 4)) + 0.2 * (1 - tight_pen))
    return float(score), reasons


def score_phonetic(text, spec):
    syl = _syls(text, spec.lang)
    assign = assign_notes(len(syl), spec.notes)
    if assign is None:
        return 0.0, ["more_syllables_than_notes"]
    pen, reasons = 0.0, []
    for s, idxs in zip(syl, assign):
        dur = sum(spec.notes[i].dur for i in idxs)
        if s.n_onset >= 2 and dur < 0.25:
            pen += 1.0; reasons.append(f"onset_cluster_short:{s.text}")
        if s.n_coda >= 2:
            pen += 1.0 if dur < 0.4 else 0.5; reasons.append(f"coda_cluster:{s.text}")
        elif s.n_coda == 1 and dur < 0.15:
            pen += 0.5; reasons.append(f"closed_short:{s.text}")
    return float(max(0.0, 1 - pen / len(syl))), reasons


def score_prosody(text, spec):
    """Soft stress/beat agreement; returns None when no stress info (e.g. EN w/o dictionary)."""
    deltas = []
    for word in analyze(text, spec.lang):
        if len(word) < 2 or all(s.stressed is None for s in word):
            continue
        deltas.append(word)
    if not deltas:
        return None, ["no_stress_info"]
    all_syl = _syls(text, spec.lang)
    assign = assign_notes(len(all_syl), spec.notes)
    if assign is None:
        return 0.0, ["more_syllables_than_notes"]
    pos, vals = 0, []
    for word in analyze(text, spec.lang):
        w_idx = list(range(pos, pos + len(word))); pos += len(word)
        if len(word) < 2 or all(s.stressed is None for s in word):
            continue
        wts = [spec.notes[assign[i][0]].beat_weight for i in w_idx]
        st = [wts[k] for k, s in enumerate(word) if s.stressed]
        un = [wts[k] for k, s in enumerate(word) if not s.stressed]
        if st and un:
            vals.append(np.mean(st) - np.mean(un))
    if not vals:
        return None, ["no_stress_contrast"]
    score = float((np.mean(vals) + 1) / 2)  # soft: stress on weaker beat lowers score, never hard-rejects
    return score, [] if score >= 0.5 else ["stress_on_weak_beats"]


def score_all(text, spec, semantic_fn=None, naturalness_fn=None):
    """semantic_fn / naturalness_fn: callables (text) -> float in [0,1], injected
    (embedding similarity + back-translation; LM log-prob normalized)."""
    out = {}
    out["singability"] = score_singability(text, spec)
    out["phonetic"] = score_phonetic(text, spec)
    out["prosody"] = score_prosody(text, spec)
    out["semantic"] = (semantic_fn(text), []) if semantic_fn else (None, ["no_semantic_fn"])
    out["naturalness"] = (naturalness_fn(text), []) if naturalness_fn else (None, ["no_naturalness_fn"])
    return out


# ---------------- ranking + escalation ----------------
class Standardizer:
    """Fit on dev-set scores per dimension; reuse unchanged on the test set."""
    def __init__(self):
        self.mu, self.sd = {}, {}

    def fit(self, rows):  # rows: list of {dim: score or None}
        for d in DIMS:
            v = np.array([r[d] for r in rows if r.get(d) is not None], float)
            if v.size:
                self.mu[d], self.sd[d] = float(v.mean()), float(v.std() or 1.0)
        return self

    def z(self, d, x):
        return (x - self.mu[d]) / self.sd[d] if d in self.mu and x is not None else 0.0


def rank(candidates, spec, weights=None, standardizer=None, semantic_fn=None,
         naturalness_fn=None, epsilon=0.15, langid=default_langid, source_conf=1.0, conf_floor=0.5):
    """candidates: list[str]. Returns dict with selected, all records, escalation flag.
    Every candidate is kept with status + reasons (STIR TranslationCandidate)."""
    w = weights or {d: 1.0 for d in DIMS}
    recs = []
    for text in candidates:
        why = hard_filters(text, spec, langid)
        r = {"text": text, "status": "rejected_hard" if why else "ranked", "reasons": why, "scores": {}}
        if not why:
            sc = score_all(text, spec, semantic_fn, naturalness_fn)
            r["scores"] = {d: v for d, (v, _) in sc.items()}
            r["score_reasons"] = {d: rs for d, (_, rs) in sc.items()}
        recs.append(r)
    live = [r for r in recs if r["status"] == "ranked"]
    unfitted = standardizer is None
    if live:
        if unfitted:  # fall back to within-set z-scores and say so
            standardizer = Standardizer().fit([r["scores"] for r in live])
        for r in live:
            r["total"] = float(sum(w.get(d, 0) * standardizer.z(d, r["scores"].get(d)) for d in DIMS))
        live.sort(key=lambda r: -r["total"])
        live[0]["status"] = "selected"
    out = {"records": recs, "selected": live[0] if live else None, "unfitted_standardizer": unfitted}
    reasons = []
    if not live:
        reasons.append("no_candidate_passed_hard_filters")
    else:
        if len(live) > 1 and live[0]["total"] - live[1]["total"] < epsilon:
            reasons.append("top2_gap_below_epsilon")
        dims_z = [standardizer.z(d, live[0]["scores"].get(d)) for d in DIMS if live[0]["scores"].get(d) is not None]
        if dims_z and (max(dims_z) - min(dims_z)) > 3.0:
            reasons.append("scorer_disagreement")
    if source_conf < conf_floor:
        reasons.append("low_source_alignment_confidence")
    out["escalate"] = bool(reasons)
    out["escalation_reasons"] = reasons
    if reasons and live:
        live[0]["status"] = "escalated" if out["escalate"] else live[0]["status"]
    return out
