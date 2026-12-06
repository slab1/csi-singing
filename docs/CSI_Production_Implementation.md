# CSI Production Implementation Documentation

This document records the production-grade enhancements added to the CrossLingua Singing Intelligence (CSI) tooling to fulfill the **Production Blueprint: Cross-Lingual Singing Translation**.

---

## 1. Architectural Alignment with the Production Blueprint

| Blueprint Module / Requirement | CSI Implementation File | Description & Production Design |
|---|---|---|
| **Module 1 (Source Separation)** | `src/csi/backend/pipeline.py` | Invokes Demucs (`--two-stems=vocals`) when installed, with explicit passthrough provenance for solo-vocal uploads. |
| **Module 2 (Transcription & Forced Alignment)** | `src/csi/transcription.py` | Integrates WhisperX / `faster-whisper` (or `CSI_WHISPERX_CMD`) to emit STIR `Transcript` + word `Segment`s and align source phrases (`src`, `source_conf`). |
| **Module 3 (Pitch & Melody Contract)** | `src/csi/f0.py`, `src/csi/notes.py`, `src/csi/stir.py` | Supports RMVPE / CREPE (`CSI_RMVPE_CMD`, `CSI_CREPE_CMD`) with YIN fallback (`extract_f0`), feeding note segmentation (`segment_notes`) and STIR v0.1 `NoteEvent` objects. |
| **Module 4 (Constrained Generation & REFFLY Loop)** | `src/csi/mlce.py`, `src/csi/cli/gen_candidates.py` | Implements hard filters, multi-objective scoring, and `critique_and_revise()` (`--revise-rounds`) feeding constraint and prosody violations back to the LLM until drafts pass. |
| **Module 5 (Phonetic & Syllable Processing)** | `src/csi/syllables.py`, `src/csi/phonetics.py` | Unified Spanish/English IPA conversion (`text_to_phonetic_sequence`), Spanish cross-word synalepha, and CMUdict ARPAbet maximal-onset syllabification. |
| **Module 6 & 7 (Synthesis, Mixing & Pitch Gate)** | `src/csi/synthesis.py`, `src/csi/mixing.py` | Score-conditioned SoulX-Singer + annotation-free YingMusic-Singer fallback triggered by `evaluate_render_pitch()` (`f0_rmse_cents`, `f0_cents_median`, `rpa`), plus pause-aware mixing. |
| **Data Interchange & Provenance (STIR v0.1)** | `src/csi/stir.py`, `schemas/stir_v0.1.schema.json` | Assembles and validates full STIR v0.1 JSON documents binding songs, stems, transcripts, segments, notes, phrases, candidates, alignments, renders, evaluations, and provenance. |
| **API & Async Worker Queue** | `src/csi/backend/app.py`, `src/csi/backend/worker.py` | FastAPI endpoints (`/api/v1/jobs`, `/api/v1/jobs/{id}/audio/{artifact}`, `/api/v1/mlce/rank`) with disk-persisted job status and optional Celery + Redis worker dispatch (`CSI_USE_CELERY=1`). |
| **Frontend Studio UI** | `src/csi/backend/static/` (`index.html`, `styles.css`, `app.js`) | Served at `/` with audio upload + rights attestation form, live job polling, interactive STIR melody/word-alignment piano-roll canvas, audio stem/render players, scoreboard gate cards, and MLCE Lyric Workbench. |
| **LLM Reproducibility & Cost Tracking** | `src/csi/llm_adapter.py` | On-disk caching keyed by model, system prompt, temperature, max tokens, and tag, augmented with request latency (`latency_s`) and token usage (`input_tokens`, `output_tokens`) metrics. |
| **Rights & Compliance Guardrails** | `src/csi/backend/app.py`, `schemas/stir_v0.1.schema.json` | Enforces explicit `Rights` attestation (`owned`, `licensed`, `public_domain`; HTTP 422 on `unverified` or missing `licensor`) and persists consent refs into STIR `song.rights`. |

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
