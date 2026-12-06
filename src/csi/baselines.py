"""Baseline ladder definitions (B0-B3) for H1. These are specs + prompt
templates; wire `llm` to whichever model client you use. No network calls here.

B0  k LLM translations (melody-unaware) -> pick closest syllable count to budget (no truncation)
B1  LLM prompted with per-phrase note/syllable budget
B2  REFFLY-style: draft -> revise to melody (iterative)
B3  MLCE: hard filter -> multi-objective ranking -> escalation
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

LLM = Callable[[str], str]


@dataclass(frozen=True)
class Phrase:
    text: str            # source lyric
    n_notes: int         # voiced notes in phrase
    n_syllables_budget: int  # target syllable count (from alignment policy)
    src_lang: str
    tgt_lang: str


B0_PROMPT = "Translate this {src} lyric into {tgt}. Return only the translation.\n\n{text}"
B1_PROMPT = (
    "Translate this {src} lyric into {tgt} so it can be sung to a melody with "
    "{n_notes} notes. Aim for exactly {budget} syllables. Preserve meaning and "
    "imagery. Return only the translation.\n\n{text}"
)
B2_REVISE = (
    "Draft {tgt} lyric: {draft}\nIt must fit {n_notes} notes ({budget} syllables). "
    "Current syllables: {cur}. Revise minimally to fit while keeping the meaning of "
    "the original: {text}\nReturn only the revised lyric."
)


def b0(p: Phrase, llm: LLM, syllables: Callable[[str, str], int], k: int = 4) -> str:
    """Melody-unaware baseline. Generates k full translations (no melody info in the
    prompt), then picks the one whose syllable COUNT is closest to the budget. It never
    truncates, so it is not a strawman; it just cannot see notes, timing or phonetics."""
    outs = [llm(B0_PROMPT.format(src=p.src_lang, tgt=p.tgt_lang, text=p.text) + ("" if i == 0 else f"\n(alternative {i})")).strip()
            for i in range(k)]
    outs = [o for o in dict.fromkeys(outs) if o]
    return min(outs, key=lambda o: (abs(syllables(o, p.tgt_lang) - p.n_syllables_budget), len(o)))


def b1(p: Phrase, llm: LLM, **_) -> str:
    return llm(B1_PROMPT.format(src=p.src_lang, tgt=p.tgt_lang, n_notes=p.n_notes,
                                budget=p.n_syllables_budget, text=p.text)).strip()


def b2(p: Phrase, llm: LLM, syllables: Callable[[str, str], int], max_rounds=3) -> str:
    draft = b0_draft = llm(B0_PROMPT.format(src=p.src_lang, tgt=p.tgt_lang, text=p.text)).strip()
    for _ in range(max_rounds):
        cur = syllables(draft, p.tgt_lang)
        if cur == p.n_syllables_budget:
            break
        draft = llm(B2_REVISE.format(tgt=p.tgt_lang, draft=draft, n_notes=p.n_notes,
                                     budget=p.n_syllables_budget, cur=cur, text=p.text)).strip()
    return draft


# B3 (MLCE) is the system under test: see the Phase 2 plan. Interface contract:
#   mlce(p, llm, hard_filters, scorers, weights, seed) -> (selected, all_candidates_with_scores)
# Rejected candidates must be kept (STIR TranslationCandidate.status).

SYSTEMS = {"B0": b0, "B1": b1, "B2": b2}
