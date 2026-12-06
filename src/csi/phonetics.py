"""Module 5 — Unified IPA phonetic conversion for STIR PhoneticSequence.

Converts Spanish (rule-based orthography -> IPA) and English (ARPAbet from
EnglishLexicon -> IPA, with letter-based fallback for OOV words) into a shared
IPA phoneme sequence with syllable indices and stress labels.
"""
from __future__ import annotations

from csi.syllables import Syl, analyze

ARPA_TO_IPA: dict[str, str] = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ",
    "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n",
    "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
    "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

_ES_VOWEL_IPA = {
    "a": "a", "á": "a", "e": "e", "é": "e", "i": "i", "í": "i",
    "o": "o", "ó": "o", "u": "u", "ú": "u", "ü": "u", "y": "i",
}

_ES_DIGRAPH_IPA = {
    "ch": ["tʃ"], "ll": ["ʝ"], "rr": ["r"], "qu": ["k"], "gu": ["ɡ"],
}

_ES_CHAR_IPA = {
    "b": "b", "c": "k", "d": "d", "f": "f", "g": "ɡ", "h": "",
    "j": "x", "k": "k", "l": "l", "m": "m", "n": "n", "ñ": "ɲ",
    "p": "p", "r": "ɾ", "s": "s", "t": "t", "v": "b", "w": "w",
    "x": "ks", "y": "ʝ", "z": "s",
}

_EN_FALLBACK_CHAR = {
    "a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɑ", "u": "ʌ", "y": "i",
    "b": "b", "c": "k", "d": "d", "f": "f", "g": "ɡ", "h": "h",
    "j": "dʒ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p",
    "q": "k", "r": "ɹ", "s": "s", "t": "t", "v": "v", "w": "w",
    "x": "ks", "z": "z",
}


def _es_segment_ipa(chunk: str, is_nucleus: bool = False) -> list[str]:
    s = chunk.lower().replace("‿", "")
    out: list[str] = []
    i = 0
    while i < len(s):
        if is_nucleus:
            v = _ES_VOWEL_IPA.get(s[i])
            if v:
                out.append(v)
            i += 1
            continue
        dig = s[i:i + 2]
        if dig in _ES_DIGRAPH_IPA:
            out.extend(_ES_DIGRAPH_IPA[dig])
            i += 2
            continue
        ch = s[i]
        ph = _ES_CHAR_IPA.get(ch, "")
        if ph:
            out.extend(list(ph) if ph == "ks" else [ph])
        i += 1
    return out


def _en_fallback_ipa(chunk: str) -> list[str]:
    out: list[str] = []
    for ch in chunk.lower():
        ph = _EN_FALLBACK_CHAR.get(ch)
        if ph:
            out.extend(list(ph) if ph == "ks" else [ph])
    return out


def syllable_to_ipa_phonemes(
    syl: Syl,
    lang: str,
    syllable_index: int,
    supported_inventory: set[str] | None = None,
) -> list[dict]:
    """Convert one Syl object into a list of STIR phoneme dicts."""
    stress_val = "primary" if syl.stressed else ("none" if syl.stressed is False else None)
    entries: list[tuple[str, str]] = []  # (ipa, role_hint)

    if syl.onset_ph is not None and syl.coda_ph is not None:
        for p in syl.onset_ph:
            entries.append((ARPA_TO_IPA.get(p, p.lower()), "onset"))
        entries.append((ARPA_TO_IPA.get(syl.nucleus, syl.nucleus.lower()), "nucleus"))
        for p in syl.coda_ph:
            entries.append((ARPA_TO_IPA.get(p, p.lower()), "coda"))
    elif lang == "es":
        for ph in _es_segment_ipa(syl.onset, is_nucleus=False):
            entries.append((ph, "onset"))
        nuc_phs = _es_segment_ipa(syl.nucleus, is_nucleus=True)
        for ph in (nuc_phs or ["a"]):
            entries.append((ph, "nucleus"))
        for ph in _es_segment_ipa(syl.coda, is_nucleus=False):
            entries.append((ph, "coda"))
    else:
        for ph in _en_fallback_ipa(syl.onset):
            entries.append((ph, "onset"))
        nuc_phs = _en_fallback_ipa(syl.nucleus)
        for ph in (nuc_phs or ["ə"]):
            entries.append((ph, "nucleus"))
        for ph in _en_fallback_ipa(syl.coda):
            entries.append((ph, "coda"))

    out = []
    for ipa, _role in entries:
        mapped = None
        if supported_inventory is not None and ipa not in supported_inventory:
            mapped = "ə" if ipa in set("ɑæʌɔɛɝɪʊəaeiou") else (next(iter(sorted(supported_inventory)), None))
        out.append({
            "ipa": ipa,
            "syllable_index": syllable_index,
            "stress": stress_val,
            "mapped_ipa": mapped,
            "_role": _role,
        })
    return out


def text_to_phonetic_sequence(
    text: str,
    lang: str,
    *,
    sequence_id: str = "seq1",
    candidate_id: str = "c0001",
    provenance_id: str = "p1",
    lexicon=None,
    supported_inventory: set[str] | None = None,
) -> tuple[dict, list[str]]:
    """Build a STIR v0.1 PhoneticSequence dict and parallel role hints for alignment."""
    words = analyze(text, lang, lexicon=lexicon)
    sylls = [s for w in words for s in w]
    phonemes: list[dict] = []
    roles: list[str] = []
    used_lexicon = False

    for idx, syl in enumerate(sylls):
        if syl.onset_ph is not None:
            used_lexicon = True
        for ph in syllable_to_ipa_phonemes(syl, lang, idx, supported_inventory=supported_inventory):
            roles.append(ph.pop("_role"))
            phonemes.append(ph)

    g2p_tool = (
        "csi.phonetics.arpabet_ipa" if used_lexicon
        else ("csi.phonetics.es_ipa_rules" if lang == "es" else "csi.phonetics.en_ipa_fallback")
    )
    seq = {
        "sequence_id": sequence_id,
        "candidate_id": candidate_id,
        "language": lang,
        "phonemes": phonemes,
        "g2p_tool": g2p_tool,
        "provenance_id": provenance_id,
    }
    return seq, roles
