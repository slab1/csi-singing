# CSI Production Implementation Documentation

This document records the production-grade enhancements added to the CrossLingua Singing Intelligence (CSI) tooling to fulfill the **Production Blueprint: Cross-Lingual Singing Translation**.

---

## 1. Architectural Alignment with the Production Blueprint

| Blueprint Module / Requirement | CSI Implementation File | Description & Production Design |
|---|---|---|
| **Module 1 (Source Separation)** | `src/csi/backend/pipeline.py` | Invokes Demucs (`--two-stems=vocals`) when installed, with explicit passthrough provenance for solo-vocal uploads. |
| **Module 2 & 3 (Pitch & Alignment Contract)** | `src/csi/notes.py`, `src/csi/mlce.py`, `src/csi/stir.py` | Continuous F0 extraction feeds into robust note segmentation (`segment_notes`), producing STIR v0.1 `NoteEvent` objects containing pitch in MIDI (`pitch_midi`), voiced status, confidence, and vibrato metadata. |
| **Module 4 (Constrained Generation & REFFLY Loop)** | `src/csi/mlce.py` | Implements hard filters (syllable budget `±1` strict or `±2` relaxed fallback, timing feasibility based on onset/coda consonant counts, punctuation-safe concept and negation matching) and multi-objective weighted scoring across semantic similarity, singability, phonetics, prosody, and naturalness. |
| **Module 5 (Phonetic & Syllable Processing)** | `src/csi/syllables.py` | Rule-based Spanish syllabification supporting cross-word synalepha (*sinalefa*) across whitespace (blocked by punctuation) and English ARPAbet maximal-onset syllabification via CMUdict lexicons. |
| **Data Interchange & Provenance (STIR v0.1)** | `src/csi/stir.py`, `schemas/stir_v0.1.schema.json` | Assembles and validates full STIR v0.1 JSON documents binding songs, stems, notes, phrases, translation candidates, evaluations, and provenance records. |
| **API & Async Worker Queue** | `src/csi/backend/app.py`, `src/csi/backend/worker.py` | FastAPI endpoints (`/api/v1/jobs`, `/api/v1/mlce/rank`) with disk-persisted job status and optional Celery + Redis worker dispatch (`CSI_USE_CELERY=1`). |
| **LLM Reproducibility & Cost Tracking** | `src/csi/llm_adapter.py` | On-disk caching keyed by model, system prompt, temperature, max tokens, and tag, augmented with request latency (`latency_s`) and token usage (`input_tokens`, `output_tokens`) metrics. |
| **Rights & Compliance Guardrails** | `schemas/stir_v0.1.schema.json` | Enforces explicit `Rights` tracking (`owned`, `licensed`, `public_domain`, `unverified`, `permitted_uses`, `voice_consent_ref`) per song. |

---

## 2. Key Technical Refinements & Bug Fixes

1. **Gate G3 Zero-Error Robustness (`src/csi/phase0.py`):**
   - Fixed an edge case where zero bad boundaries (`n_bad == 0`) with confidence scores present returned `NaN`, incorrectly triggering an `"incomplete"` gate status instead of passing (`1.0`).

2. **Train/Validation Normalization Leakage Prevention (`src/csi/cli/import_ratings.py`):**
   - Refactored `import_ratings` to compute standardization parameters (`mu`, `sd`) strictly on the training-split pair subset before evaluating held-out log-loss and accuracy against equal weights, preventing test leakage.

3. **Dynamic Programming Note Assignment (`src/csi/mlce.py`):**
   - Added syllable-aware dynamic programming note partitioning in `assign_notes()` to handle unequal note durations and syllable timing constraints gracefully beyond simple uniform distribution.

4. **High-Note Closed-Vowel Phonetic Penalty (`src/csi/mlce.py`):**
   - Integrated `pitch_midi` propagation into `Note` and `manifest_items()`, enabling `score_phonetic()` to penalize high-pitched sustained closed/high vowels (e.g., /i/, /u/) which are physically difficult to sustain at high frequencies.

---

## 3. Usage & Verification

Install with dev and backend extras, run tests, and start the API server:

```bash
pip install -e ".[dev,backend]"
pytest
uvicorn csi.backend.app:app --host 0.0.0.0 --port 3000
```
