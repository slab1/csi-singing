# CSI Phase 2: MLCE v1 Plan (months 4-8)

Goal: test H1 (joint note-syllable constraints improve singability) with a **non-learned** MLCE v1: hard filter + multi-objective ranking + escalation. No learned components until H1 is answered, so any gain is attributable to the constraints, not to a trained model.

Entry condition: Phase 0 gates passed for the chosen language pair; Phase 1 harness frozen.

## 1. MLCE v1 pipeline (B3)
Per phrase, with source phrase, its notes, and the alignment policy from STIR:

1. **Candidate generation:** N = 12 candidates per phrase from the LLM, varied by temperature and by prompt variant (literal / imagery-preserving / compressed). Fixed seeds. Store all in STIR as `TranslationCandidate`.
2. **Hard filters** (reject with a logged reason; rejected candidates are kept):
   | Filter | Rule (initial) |
   |---|---|
   | Language | Language ID = target with confidence >= 0.9 |
   | Syllable budget | Syllables within [budget - 1, budget + 1], where budget derives from note count and allowed melisma |
   | Timing feasibility | Each syllable's minimum duration (onset consonants + nucleus) fits its assigned note span; threshold per language, calibrated on GTSinger |
   | Pronunciation | Every word has a G2P result; no unmapped phonemes for the chosen synthesizer |
   | Critical concepts | Required entities/negations/numbers from the source (extracted once, human-checked on the dev set) appear in the candidate |
3. **Multi-objective ranking:** standardize each scorer (z-score on the dev set), then weighted sum with lambda from Bradley-Terry fit. Until fitted, use equal weights and mark results "unfitted".
4. **Escalation:** send to human review when top-2 score gap < epsilon (tune on dev), when any scorer disagrees strongly with the others, or when ASR/alignment confidence on the source phrase is low.

## 2. Scorers
| Scorer | v1 method | Notes |
|---|---|---|
| Semantic | Multilingual sentence-embedding similarity to source, plus back-translation similarity | Embedding similarity alone misses negation; keep the critical-concept hard filter |
| Singability | Syllable/note fit: budget deviation, melisma count, fraction of syllables on strong notes with long vowels, note-density penalty | Core of H1 |
| Phonetic | Penalties for consonant clusters on short notes, closed syllables on long notes, hard-to-sustain vowels on high notes | Language-specific tables from a phonologist or native consultant |
| Prosody | Lexical stress vs. metrical weight, scored as soft agreement (not "stress must be on the downbeat") | Allow syncopation: score against the phrase's own accent pattern |
| Naturalness | LM log-probability per token, length-normalized | Weak signal; weight is expected to fit low |

Each scorer outputs a scalar plus a short machine-readable reason list (feeds the failure taxonomy).

## 3. Experiment design for H1
**Systems:** B0, B1, B2, B3 (B2 is the closest prior art, so the B3-vs-B2 comparison is the headline).

**Data:**
- Dev set (tuning only): 30 songs. Used for thresholds, epsilon, lambda fitting.
- Test set (frozen, untouched until final run): 45 songs. Language pair as decided in Phase 0. Songs sampled across tempo and syllable density; log both so results can be sliced.
- Rights status verified for every song before inclusion.

**Primary endpoint:** mean singability rating (1-5) per song, B3 vs B2, from blind human raters. Render all systems with the same synthesizer, voice, and seed so differences come from lyrics only.

**Secondary endpoints:** meaning rating (bilingual raters), intelligibility (ASR CER on renders plus native rating), melody fidelity (F0 cents, onset F1), pairwise preference (Bradley-Terry strengths), hard-filter rejection rates.

**Raters:** >= 3 native or fluent target-language raters per clip, randomized order, 2 attention-check clips per session, alpha reported per dimension. If alpha < 0.5, add raters before interpreting.

**Analysis (pre-registered):**
- Primary: paired comparison on per-song means (song is the unit; phrases within a song are correlated). Report effect size with 95% CI.
- Multiple comparisons: Holm correction across B3 vs {B0, B1, B2}.
- Robustness: mixed-effects model with song and rater random effects; sensitivity to lambda (equal weights vs fitted vs +-50%).
- Slices: tempo, syllable density, melisma-heavy phrases, per-language direction.
- Negative results reported: if B3 does not beat B1, the "joint optimization" claim fails and the paper becomes an analysis of what prompting already achieves.

## 4. Sample size (computed, paired t-test on per-song means, 80% power)
| Standardized effect (d) | alpha = 0.05 | alpha = 0.0167 (Holm, 3 comparisons) |
|---|---|---|
| 0.3 (small) | 90 songs | 120 songs |
| 0.5 (medium) | 34 songs | 45 songs |
| 0.8 (large) | 15 songs | 20 songs |

Pairwise-preference alternative (binomial test, preference rate for B3 over B2):
| True preference rate | n = 0.05 | n = 0.0167 |
|---|---|---|
| 0.60 | 199 | 262 |
| 0.65 | 90 | 117 |
| 0.70 | 49 | 67 |

**Choice:** 45 test songs powers a medium effect (d = 0.5) after Holm correction. A small effect is not detectable at this size; if the pilot suggests d near 0.3, extend to ~120 songs or switch the unit to phrase-level with a mixed model (needs an intra-song correlation estimate from the dev set). The effect size is an assumption: estimate it from the dev set before fixing the final test size, and record that in the pre-registration.

## 5. Calibration of lambda
- Collect pairwise human preferences on dev-set candidate pairs (target >= 1,500 pairs, 3 raters each, stratified by score gaps so pairs are informative).
- Fit with `fit_lambdas()` on standardized score differences; report bootstrap CIs.
- Held-out check: fitted lambda must beat equal weights on pairs it was not trained on. If it does not, keep equal weights.

## 6. Risks
| Risk | Mitigation |
|---|---|
| Rater cost and agreement | Pilot with 10 clips first; shorten clips; report alpha |
| Synthesizer artifacts mask lyric quality | Fixed synthesizer; add a "rate the lyrics only (text + score)" condition |
| Scorer gaming (B3 wins on its own metrics, not human ratings) | Primary endpoint is human rating only; automatic scorers are never the headline result |
| Dev/test leakage | Test set sealed; single run; hash of test manifest in pre-registration |
| Hard filters reject everything for hard phrases | Log empty-candidate rate; fallback to relaxed budget +-2 and mark phrase "relaxed" |
| LLM nondeterminism | Fixed seeds where supported; store all raw outputs so evaluation is reproducible even if regeneration is not |

## 7. Timeline
| Weeks | Work |
|---|---|
| 1-3 | Implement filters and scorers; unit tests; dev-set smoke run |
| 4-6 | Rater setup, pairwise collection, lambda fit |
| 7-8 | Freeze configuration and pre-register; generate all systems on the test set |
| 9-12 | Render, rate, analyze, ablations (remove each scorer, remove each hard filter) |
| 13-16 | Write-up; decision on Phase 3 (SVQ gating, storage hardening) |

## Deliverables
1. MLCE v1 code with tests and a configuration file frozen by hash.
2. Dev-set report: filter rejection rates, scorer distributions, lambda fit.
3. H1 results with effect sizes, CIs, ablations, and failure-mode counts.
4. Go / no-go for learned components (a trained scorer or a fine-tuned candidate generator).
