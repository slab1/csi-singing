# CSI Production Roadmap & Architecture Suggestions

Based on the production blueprint and the implemented codebase, here are strategic recommendations for moving from research tooling to a production-grade scalable service.

## 1. Infrastructure & Scaling (Moving Past In-Memory Jobs)
- **Celery / RQ + Redis Worker Queue:** Replace synchronous or in-memory execution loops with asynchronous workers. Long-running tasks like Demucs stem separation, WhisperX forced alignment, and LLM translation candidate generation (`csi-gen`) should be dispatched as background jobs.
- **Object Storage (S3 / GCS) Integration:** Store audio stems (`lead_vocal`, `instrumental`), intermediate F0 numpy/CSV contours, and rendered WAV files in S3-compatible object storage rather than local disk. STIR documents should store URIs and sha256 checksums pointing directly to object storage.
- **GPU Worker Pods & Autoscaling:** Isolate heavy GPU-bound inference (Demucs separation, RMVPE/CREPE pitch tracking, SoulX-Singer synthesis) into dedicated Kubernetes GPU worker pods with NVIDIA MIG partitioning. Keep CPU-bound tasks (transcription, LLM translation API calls, JSON validation) on lighter auto-scaling worker nodes.

## 2. Advanced Algorithmic Enhancements
- **Multi-Strategy Alignment Selector:** As noted in the alignment literature, timestamp-based and phoneme-based alignment methods perform differently depending on phrasing (sustained vs. rapid notes). Implement per-song alignment strategy selection in Module 2 based on syllable density and tempo.
- **Tone-Constraint Penalties for Lexical Languages:** For Cantonese and Mandarin extension tracks, implement a tone-melody conflict scorer in `mlce.py` that penalizes rising/falling lexical tones running contrary to melodic contour intervals.
- **Active Learning for Bradley-Terry Weights:** Use uncertainty sampling when selecting pairs for rater evaluation (`csi-pairs`) to prioritize close-call candidate pairs where score differences near epsilon, maximizing the information gain of human raters during Bradley-Terry lambda fitting.

## 3. Developer Experience & Observability
- **OpenTelemetry Tracing:** Instrument CLI entry points (`csi-run`, `csi-gen`, `csi-phase0`) and FastAPI endpoints with OpenTelemetry spans to track execution latency per module (Separation $\to$ Alignment $\to$ Pitch $\to$ Translation $\to$ Scoring $\to$ Synthesis).
- **Automated Schema Regression Tests:** Expand `tests/test_schema.py` to continuously validate all intermediate JSON artifacts (manifests, candidate pools, sensitivity reports, and STIR outputs) against `schemas/stir_v0.1.schema.json` in CI/CD.
