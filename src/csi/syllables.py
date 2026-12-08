"""Syllabifier. Spanish: rule-based (reasonably reliable). English: uses a CMUdict-format
pronunciation lexicon when one is loaded (ARPAbet syllabification by maximal onset, with
lexical stress); words missing from the lexicon fall back to a rough letter-based guess and
are flagged `guessed=True`. With NO lexicon, all English is guessed and carries no stress."""
from __future__ import annotations
import contextvars
import re
from dataclasses import dataclass

ES_STRONG, ES_WEAK_ACC = set("aeoáéó"), set("íú")
VOWELS = set("aeiouáéíóúüy")
ONSET_CLUSTERS = {"pl", "pr", "bl", "br", "tr", "dr", "cl", "cr", "gl", "gr", "fl", "fr", "kl", "kr"}
EN_EXTRA_ONSETS = {"st", "sp", "sk", "sl", "sm", "sn", "sw", "th", "sh", "ch", "wh", "tw", "str", "spr", "spl", "scr"}


@dataclass
class Syl:
    text: str
    onset: str
    nucleus: str
    coda: str
    stressed: bool | None = None  # None = unknown
    onset_ph: tuple | None = None  # ARPAbet phones when lexicon-derived
    coda_ph: tuple | None = None
    guessed: bool = False          # True: letter-based guess, not from a lexicon

    @property
    def n_onset(self):
        return len(self.onset_ph) if self.onset_ph is not None else len(self.onset)

    @property
    def n_coda(self):
        return len(self.coda_ph) if self.coda_ph is not None else len(self.coda)


def _is_vowel(c, lang, i, w):
    if lang == "en" and c == "y":
        return i > 0 or len(w) == 1
    return c in VOWELS and not (lang == "es" and c == "y" and not (i == len(w) - 1))


def _split_nuclei(run, lang):
    if lang != "es":
        return [run]
    parts, cur = [], run[0]
    for ch in run[1:]:
        prev = cur[-1]
        hiatus = ((prev in ES_STRONG and ch in ES_STRONG) or prev in ES_WEAK_ACC or ch in ES_WEAK_ACC)
        if hiatus:
            parts.append(cur); cur = ch
        else:
            cur += ch
    parts.append(cur)
    return parts


def _split_consonants(cons, lang):
    """Return (coda_of_previous, onset_of_next)."""
    n = len(cons)
    if n <= 1:
        return "", cons
    clusters = ONSET_CLUSTERS | (EN_EXTRA_ONSETS if lang == "en" else set())
    if n == 2:
        return ("", cons) if cons in clusters or cons in ("ch", "ll", "rr") else (cons[0], cons[1])
    last2, last3 = cons[-2:], cons[-3:]
    if lang == "en" and last3 in clusters:
        return cons[:-3], last3
    if last2 in clusters or last2 in ("ch", "ll", "rr"):
        return cons[:-2], last2
    return cons[:-1], cons[-1]


def syllabify_word(word, lang):
    w = word.lower()
    if not w:
        return []
    if lang == "en" and len(w) > 2 and w.endswith("e") and w[-2] not in VOWELS and not w.endswith("le"):
        core_tail = "e"  # silent e: attach to previous syllable's coda text, not a nucleus
        w_core = w[:-1]
    else:
        core_tail, w_core = "", w
    toks, i = [], 0
    while i < len(w_core):
        if _is_vowel(w_core[i], lang, i, w_core):
            j = i
            while j < len(w_core) and _is_vowel(w_core[j], lang, j, w_core):
                j += 1
            toks.append(("V", w_core[i:j])); i = j
        else:
            j = i
            while j < len(w_core) and not _is_vowel(w_core[j], lang, j, w_core):
                j += 1
            toks.append(("C", w_core[i:j])); i = j
    nuclei, onset0 = [], ""
    seq = []
    for kind, s in toks:
        if kind == "V":
            seq.extend(("V", p) for p in _split_nuclei(s, lang))
        else:
            seq.append(("C", s))
    if not any(k == "V" for k, _ in seq):
        return [Syl(w, "", w, "", None)]
    sylls, pending_onset = [], ""
    idx = [k for k, (t, _) in enumerate(seq) if t == "V"]
    if seq[0][0] == "C":
        pending_onset = seq[0][1]
    for n, k in enumerate(idx):
        nucleus = seq[k][1]
        nxt = seq[k + 1] if k + 1 < len(seq) else None
        coda = ""
        onset_next = ""
        if nxt and nxt[0] == "C":
            if n == len(idx) - 1:
                coda = nxt[1]
            else:
                coda, onset_next = _split_consonants(nxt[1], lang)
        sylls.append(Syl("", pending_onset, nucleus, coda))
        pending_onset = onset_next
    if core_tail:
        sylls[-1].coda += core_tail  # written 'e' is silent: kept for text, flagged by caller if needed
    for s in sylls:
        s.text = s.onset + s.nucleus + s.coda
    return sylls


def _es_stress(sylls, word):
    n = len(sylls)
    if n < 2:
        return None
    acc = [k for k, s in enumerate(sylls) if any(c in "áéíóú" for c in s.nucleus)]
    if acc:
        pos = acc[0]
    else:
        w = word.lower()
        pos = n - 2 if w[-1] in "aeiouns" else n - 1
    return pos


# ---------------- English lexicon (CMUdict format) ----------------
ARPA_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
_ONSET2 = {("P", "L"), ("P", "R"), ("B", "L"), ("B", "R"), ("T", "R"), ("D", "R"), ("K", "L"), ("K", "R"),
           ("G", "L"), ("G", "R"), ("F", "L"), ("F", "R"), ("TH", "R"), ("SH", "R"),
           ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"), ("S", "L"), ("S", "W"), ("S", "F"),
           ("T", "W"), ("D", "W"), ("K", "W"), ("G", "W"), ("TH", "W"),
           ("P", "Y"), ("B", "Y"), ("K", "Y"), ("F", "Y"), ("M", "Y"), ("N", "Y"), ("HH", "Y"), ("V", "Y")}
_ONSET3 = {("S", "P", "L"), ("S", "P", "R"), ("S", "T", "R"), ("S", "K", "R"), ("S", "K", "W"),
           ("S", "K", "L"), ("S", "P", "Y"), ("S", "T", "Y"), ("S", "K", "Y")}


def _legal_onset(cand):
    k = len(cand)
    return (k == 0 or (k == 1 and cand[0] != "NG") or (k == 2 and cand in _ONSET2)
            or (k == 3 and cand in _ONSET3))


def syllabify_phones(phones):
    """ARPAbet phones (stress digits allowed) -> list[Syl], maximal-onset principle."""
    base = [re.sub(r"\d", "", p) for p in phones]
    stress = [(p[-1] if p[-1].isdigit() else "") for p in phones]
    vidx = [i for i, p in enumerate(base) if p in ARPA_VOWELS]
    if not vidx:
        return [Syl(" ".join(base), "", " ".join(base), "", None, (), (), False)]
    bounds = [0]          # start index of each syllable's onset
    for a, b in zip(vidx, vidx[1:]):
        cons = base[a + 1:b]
        for k in range(min(len(cons), 3), -1, -1):
            if _legal_onset(tuple(cons[len(cons) - k:])):
                bounds.append(b - k)
                break
    bounds.append(len(base))
    out = []
    for n, v in enumerate(vidx):
        start, end = bounds[n], bounds[n + 1]
        onset, nucleus, coda = tuple(base[start:v]), base[v], tuple(base[v + 1:end])
        out.append(Syl(" ".join(base[start:end]), " ".join(onset), nucleus, " ".join(coda),
                       stress[v] == "1", onset, coda, False))
    if len(out) == 1:
        out[0].stressed = None                 # monosyllables carry no stress contrast
    return out


class EnglishLexicon:
    """Word -> pronunciation lookup. Build from a CMUdict-format file (`WORD  PH PH ...`;
    comment lines start with ';;;'; variants `WORD(2)` keep only the first pronunciation)."""

    def __init__(self, entries):
        self.entries = {w.lower(): list(p) for w, p in entries.items()}
        self._cache = {}

    @classmethod
    def from_cmudict_file(cls, path):
        entries = {}
        with open(path, encoding="latin-1") as f:
            for line in f:
                if not line.strip() or line.startswith(";;;"):
                    continue
                word, _, rest = line.strip().partition(" ")
                word = re.sub(r"\(\d+\)$", "", word).lower()
                phones = rest.split()
                if word and phones:
                    entries.setdefault(word, phones)
        return cls(entries)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, word):
        return word.lower() in self.entries

    def lookup(self, word):
        """list[Syl] or None when the word is not in the lexicon."""
        w = word.lower()
        if w not in self._cache:
            self._cache[w] = syllabify_phones(self.entries[w]) if w in self.entries else None
        hit = self._cache[w]
        return None if hit is None else [Syl(s.text, s.onset, s.nucleus, s.coda, s.stressed,
                                             s.onset_ph, s.coda_ph, False) for s in hit]


_DEFAULT_LEXICON = None
_REQUEST_LEXICON: contextvars.ContextVar = contextvars.ContextVar("csi_request_lexicon", default=None)


def set_default_lexicon(lexicon):
    """Use `lexicon` for English everywhere (None clears it)."""
    global _DEFAULT_LEXICON
    _DEFAULT_LEXICON = lexicon


def get_default_lexicon():
    ctx_lex = _REQUEST_LEXICON.get()
    return ctx_lex if ctx_lex is not None else _DEFAULT_LEXICON


def _starts_with_vowel_sound(word, first_syl):
    if first_syl.onset == "":
        return True
    if first_syl.onset == "h":
        # Silent 'h' + vowel (except consonantal 'hie'/'hue' glides)
        return not word.startswith(("hie", "hue"))
    return False


def _ends_with_vowel_sound(last_syl):
    return last_syl.coda == "" and bool(last_syl.nucleus) and last_syl.nucleus[-1] in (VOWELS | {"y"})


def analyze(text, lang, lexicon=None, synalepha=True):
    """Return a list of words, each a list of Syl. Spanish: rule-based with stress
    (and cross-word synalepha across whitespace when synalepha=True).
    English: lexicon lookup (with stress) when available, else letter-based guess (guessed=True,
    no stress)."""
    lexicon = lexicon if lexicon is not None else get_default_lexicon()
    matches = list(re.finditer(r"[a-záéíóúüñ']+", text.lower()))
    out = []
    spans = []
    raw_words = []
    for m in matches:
        raw = m.group(0)
        w = raw.replace("'", "")
        if lang == "en" and lexicon is not None:
            hit = lexicon.lookup(raw.strip("'")) or lexicon.lookup(w)
            if hit:
                out.append(hit)
                spans.append((m.start(), m.end()))
                raw_words.append(w)
                continue
        syl = syllabify_word(w, lang)
        if lang == "es":
            pos = _es_stress(syl, w)
            for k, s in enumerate(syl):
                s.stressed = None if pos is None else (k == pos)
        else:
            for s in syl:
                s.guessed = True
        out.append(syl)
        spans.append((m.start(), m.end()))
        raw_words.append(w)
    if lang == "es" and synalepha and len(out) > 1:
        for i in range(len(out) - 1):
            if not out[i] or not out[i + 1]:
                continue
            sep = text[spans[i][1]:spans[i + 1][0]]
            if sep.strip():  # punctuation break blocks synalepha
                continue
            prev_s, next_s = out[i][-1], out[i + 1][0]
            if _ends_with_vowel_sound(prev_s) and _starts_with_vowel_sound(raw_words[i + 1], next_s):
                prev_s.text = f"{prev_s.text}‿{next_s.text}"
                prev_s.nucleus = prev_s.nucleus + next_s.nucleus
                prev_s.coda = next_s.coda
                if prev_s.stressed is not None or next_s.stressed is not None:
                    prev_s.stressed = bool(prev_s.stressed or next_s.stressed)
                out[i + 1].pop(0)
        out = [w for w in out if w]
    return out


def count_syllables(text, lang, lexicon=None, synalepha=True):
    return sum(len(w) for w in analyze(text, lang, lexicon, synalepha=synalepha))


def lexicon_misses(text, lexicon=None):
    """English words in `text` that are not in the lexicon (their syllables are guesses)."""
    lexicon = lexicon if lexicon is not None else get_default_lexicon()
    words = re.findall(r"[a-z']+", text.lower())
    if lexicon is None:
        return words
    return [w for w in words if w.strip("'") not in lexicon and w.replace("'", "") not in lexicon]
