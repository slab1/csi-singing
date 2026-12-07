# csi-singing

Research tooling for **CrossLingua Singing Intelligence (CSI)**: translating sung lyrics so they stay singable on the original melody. Contains the STIR schema, the MLCE v1 constraint engine, an evaluation harness, and the scripts for the Phase 2 H1 experiment.

**Status:** research code. All tests pass, but only on synthetic or stubbed inputs. No real audio, singing model, live LLM call or human ratings have been used yet. See "Known limits" below.

## Layout

```
src/csi/
  metrics.py          F0 / onset / WER / CER / alignment metrics, Krippendorff alpha
  bradley_terry.py    system ranking and lambda fit from pairwise preferences
  baselines.py        B0-B2 baselines (B3 is MLCE)
  syllables.py        syllabifier: Spanish rules; English via a CMUdict-format lexicon (rule-based guess if absent)
  langid.py           trainable character n-gram language ID (+ optional langdetect adapter)
  audio.py, f0.py     WAV I/O and a numpy YIN F0 tracker (baseline; import RMVPE/CREPE output via load_f0)
  notes.py            F0 -> STIR note events (with vibrato) -> run_manifest phrases
  phase0.py           Phase 0 toolbox: f0, notes, and the G1/G2/G3 gate evaluators
  sensitivity.py      how stable MLCE's selections are under lambda changes (offline, from csi-run output)
  mlce.py             hard filters, scorers, ranking, escalation
  llm_adapter.py      Claude API backend + on-disk response cache
  semantic.py         semantic and naturalness scorers
  cli/                command-line entry points (below)
schemas/              STIR v0.1 JSON Schema
examples/             sample manifests and a stub-LLM smoke test
docs/                 Phase 0 protocol, Phase 2 plan
tests/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[llm,dev]"          # add ",embed" for sentence-transformers
export ANTHROPIC_API_KEY=...         # only needed for csi-gen and --llm-scorers
pytest
```

### English pronunciations and language ID (recommended before real runs)

```bash
# 1. English syllables + stress: point at a CMUdict-format file (e.g. cmudict.dict from the CMU Pronouncing Dictionary project)
csi-run manifest.json --out results.json --lexicon cmudict.dict
# 2. Language ID: fit once on one text file per language (one line per sample; lyric-like text works best), then reuse
csi-langid fit es=spanish.txt en=english.txt --out langid.json
csi-langid check langid.json es "Nunca te dejaré"
csi-run manifest.json --out results.json --langid langid.json
```

Without a lexicon, English syllables are letter-based guesses with no stress (flagged `guessed`). The language-ID model only knows the languages you fit, so include every language candidates might drift into. Neither file ships with the repo.

Without installing, `PYTHONPATH=src python -m csi.cli.run_manifest ...` also works, and `pytest` finds the package through `pyproject.toml`.

## Pipeline

| Step | Command | Output |
| --- | --- | --- |
| 1. Generate | `csi-gen manifest_src.json --out with_candidates.json` | B0-B2 outputs + B3 candidate pool (`--dry-run` counts API calls first, about 20 per phrase) |
| 2. Filter, score, rank | `csi-run with_candidates.json --out results.json --llm-scorers` | every candidate with status, reasons, scores (`--judge`, `--embedder`, `--weights` optional) |
| 2b. Weight robustness | `csi-sensitivity results.json --weights weights.json` | share of phrases whose selected candidate changes under equal weights and each weight scaled by 0.5 and 1.5; lists fragile phrases |
| 3. Rater sheets | `csi-pairs results.json --manifest manifest_src.json --raters 3` | blinded `rater_*.csv` + private `pairs_key.json` |
| 4. Rate | raters fill the `preference` column (A, B or tie) | |
| 5. Fit weights | `csi-ratings pairs/pairs_key.json pairs/rater_*.csv --out weights.json` | lambda weights; falls back to equal weights if the fit does not beat them on held-out pairs |
| 6. Analyze H1 | `csi-analyze ratings.csv --out report/` | paired B3 vs B0/B1/B2, Holm-corrected, with CIs and slices |

Manifest format: see `examples/manifest_src.json` and the docstring at the top of `src/csi/cli/run_manifest.py`.

Try it without any API: `csi-run examples/manifest.json --out /tmp/results.json --csv /tmp/results.csv` and `python examples/smoke_test.py`.

## Phase 0 toolbox

```bash
csi-phase0 f0 song.wav --out song_f0.csv                   # YIN baseline; or import RMVPE/CREPE output (CSV time_s,f0_hz[,confidence])
csi-phase0 notes song_f0.csv --out song_notes.json --tempo 96 --lang es
csi-phase0 g2 pairs.csv --out g2.json                      # pairs.csv: song_id,ref_f0,est_f0[,cause]
csi-phase0 g3 words.csv --out g3.json                      # words.csv: song_id,ref_onset,est_onset[,confidence]
csi-g1 items.json --synth S1=mod:fn --asr mod:fn --out-dir wavs --out clips.csv   # render + ASR + F0 (plug-in callables)
csi-phase0 g1 clips.csv --ratings ratings.csv --out g1.json  # clips.csv: arm,clip_id,cer[,intelligibility,f0_cents]; arm REF = real recordings
```

`csi-g1` takes `synth(text, notes, out_wav)` and `asr(wav) -> str` callables (`module:function` or `file.py:function`). `--asr csi.g1:faster_whisper_asr` is a ready-made ASR (`pip install -e ".[asr]"`; set `CSI_WHISPER_MODEL` to a size name or a local model directory, `CSI_ASR_LANG=es`). A failed render is recorded as an error row. Tested with fakes only.

`notes` writes STIR-schema note events, a provenance record, and `manifest_items` ready for `csi-gen` / `csi-run` (add `src`, `src_lang`, `candidates`). The gate commands print pass/fail per criterion using the proposed thresholds in `docs/CSI_Phase0_Protocol.md`; freeze them in the pre-registration and pass that file with `--thresholds`. A criterion without data is reported `missing` and the gate `incomplete`, never `pass`.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on every push to `main`, every pull request, and on demand:

1. **test**: `pytest` on Python 3.10 to 3.13, then installs the package for real and runs all six `csi-*` commands plus an offline end-to-end run on `examples/`.
2. **build**: builds the sdist and wheel, runs `twine check`, installs the wheel into a clean virtualenv and runs it, and keeps the files as a downloadable artifact.
3. **release**: only on a version tag. `git tag v0.1.0 && git push origin v0.1.0` creates a GitHub Release with the built packages attached and generated notes.

Nothing is published to PyPI, and no secrets are needed: the workflow uses the built-in `GITHUB_TOKEN`. Dependabot opens weekly PRs for Actions and pip updates. Tests never call the LLM API, so CI needs no API key.

## Experiment plan

- `docs/CSI_Phase0_Protocol.md`: feasibility gates (Spanish synthesis, separation and pitch, alignment).
- `docs/CSI_Phase2_MLCE_v1_Plan.md`: MLCE v1 design, H1 test, power analysis, lambda calibration.
- `schemas/stir_v0.1.schema.json`: interchange format (validated by `tests/test_schema.py`).

## Known limits

- The YIN tracker is a baseline: on synthetic singing it is exact when clean and at 10 dB SNR but fails at 5 dB white noise, and it assumes one voice. It has never seen real recordings or polyphonic mixes; run RMVPE/CREPE for gate G2 and import their output.
- Note extraction is pitch-only: repeated notes of the same pitch with no rest merge into one note (onsets must come from the audio or the alignment step), and its thresholds are untuned on real singing.
- Gate thresholds are the protocol's proposed starting values, not benchmarks.
- English syllables are guesses unless you supply a lexicon (`--lexicon`); words missing from it fall back to the guess (`csi.syllables.lexicon_misses` lists them). ARPAbet syllable boundaries use a standard maximal-onset rule, not a gold-standard syllabification.
- Language ID was only tested on a tiny hand-written corpus (40 lines per language, 10 held-out lines); fit it on a real corpus and check it on held-out lyrics before real runs. The stopword heuristic remains the default when no profile is given.
- `SentenceTransformerEmbedder` and `LangdetectLangID` are untested; without an embedder, back-translation similarity is lexical and penalizes paraphrase.
- LLM judge and fluency scorers are unvalidated against human ratings.
- `csi-analyze` uses a two-way bootstrap, not a mixed-effects model; run one before publication.
- The Claude API adapter has not been run against the live service; try one phrase and inspect `llm_cache/`.
- No candidate synthesizer is documented to support Spanish singing (Phase 0 gate G1).


## G1 inside the pipeline

When a job synthesizes renders and an ASR backend is installed, each render evaluation also carries `cer` and `wer` (ASR of the dry render against the sung text; `csi.g1.render_intelligibility`). They are reported, not gated: the G1 CER threshold is relative to real recordings (see the Phase 0 protocol). With no ASR the metrics are simply absent and the Studio shows "not measured". Tested with a fake ASR only.
