# CSI Phase 0 Experiment Protocol (v0.1)

Duration: 4 weeks. Purpose: decide go / re-scope before any MLCE work.
All thresholds are **proposed starting values**; calibrate against the ground-truth baselines in each test and freeze them before running (pre-registration).

## Decision this phase answers
1. Can any singing-voice synthesizer produce intelligible, on-pitch **Spanish**? (Gate G1)
2. Does separation + F0 extraction preserve enough pitch information to drive note extraction? (Gate G2)
3. Can lyrics be aligned to sung audio precisely enough to build STIR? (Gate G3)

If G1 fails for all arms, switch launch pair to English↔Mandarin. G2/G3 failures trigger scope limits (cleaner sources, manual correction), not a pair change.

## Pre-registration (freeze before week 1 ends)
- Systems, test sets, metrics, thresholds, rater counts, random seeds, model versions/commit hashes.
- Any deviation is logged with a reason in `deviations.md`.

## Test 1: Spanish SVS feasibility (G1)
**Data:** 30 Spanish phrases from the GTSinger Spanish subset, held out from any fine-tuning. Each has a score (notes + lyrics) and a real recording, which is the ground-truth baseline. Check dataset license for the evaluation use first.

**Arms:**
| Arm | Description |
|---|---|
| A1 | SoulX-Singer zero-shot, Spanish lyrics via G2P/IPA mapping to nearest supported phonemes |
| A2 | YingMusic-Singer V1 (not the deprecated beta), same input |
| A3 | Best of A1/A2 fine-tuned on GTSinger Spanish (train split only). Cost it: GPU hours, VRAM, wall time |
| REF | Real recordings (upper bound) |

**Metrics**
- Intelligibility: Whisper (Spanish) CER/WER on rendered vocals; REF gives the floor.
- Human intelligibility: 3 native Spanish speakers, 1–5 per clip, blind and shuffled; report Krippendorff's alpha.
- Pitch fidelity: median absolute F0 error (cents) vs. target score on voiced frames; note-onset F1 (50 ms tolerance).
- Pronunciation failures: count of clips with a rater-flagged wrong phoneme, categorized (vowel, trill/tap, cluster, final consonant).

**Proposed pass (per arm):** CER ≤ REF CER + 10 points absolute; mean human intelligibility ≥ 3.5; median F0 error ≤ 50 cents; alpha ≥ 0.5 (else add raters before concluding).

**Outcomes**
- Any zero-shot arm passes → proceed with Spanish.
- Only A3 passes → proceed, add fine-tuning to the plan and budget.
- None pass → re-scope to English↔Mandarin; Spanish becomes a research track.

## Test 2: Separation and pitch degradation (G2)
**Data:** 20-song pilot: 10 licensed/owned/public-domain pop songs (slow to moderate tempo) plus 10 synthetic mixes (GTSinger clean vocals + licensed instrumentals) where the clean vocal is ground truth.

**Pipeline:** Demucs (and 1–2 newer separators if available offline) → RMVPE and CREPE.

**Metrics (vs. F0 from the clean vocal, synthetic set):** raw pitch accuracy (50 cents), raw chroma accuracy, voicing recall/false-alarm, octave-error rate. On the real set, compare RMVPE directly on the mix vs. on separated vocals and flag disagreements above 100 cents for manual review.

**Proposed pass:** RPA ≥ 0.85 and octave-error rate ≤ 5% on solo-lead clips; report per-song failures with a cause label (harmony, breathiness, reverb, bleed).

## Test 3: Alignment feasibility (G3)
**Data:** 10 songs (5 EN, 5 ES), words hand-bounded by one annotator, 20% double-annotated.

**Method:** WhisperX word proposals → singing-specific refinement (constrain by note onsets); compare with proposals alone.

**Metrics:** word-onset error median and 90th percentile; fraction of words flagged low-confidence; annotator agreement.

**Proposed pass:** median ≤ 50 ms, P90 ≤ 150 ms, and low-confidence flags catch ≥ 80% of boundaries with error > 150 ms (confidence must be informative).

## Rights and ethics (before any ingestion)
- Rights record per song (owner, license, permitted uses) and consent record per voice, stored with the file.
- No unlicensed commercial recordings in the pilot; no voice cloning of anyone without documented consent.
- Audit licenses of SoulX-Singer / YingMusic-Singer weights, GTSinger, and dependencies; record outcome in `license_audit.md`.

## Logging and reproducibility
- Every run: model name, commit/version, config, seed, input hash, output hash, date.
- Fixed seeds; 3 seeds for stochastic synthesis, report mean ± SD.

## Deliverables (end of week 4)
1. `phase0_report.md`: results per gate, pass/fail, failure taxonomy.
2. Go / re-scope recommendation with cost estimates (fine-tuning, annotation, rater time).
3. Frozen evaluation harness (scripts + manifests) reused in Phase 1.

## Timeline
| Week | Work |
|---|---|
| 1 | Pre-registration, license audit, environment, data prep, rater recruitment |
| 2 | Test 1 (A1, A2) and Test 2 |
| 3 | Test 1 (A3 fine-tune), Test 3 |
| 4 | Human ratings, analysis, report, go/re-scope decision |
