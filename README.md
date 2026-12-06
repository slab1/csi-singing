# csi-singing

Research tooling for **CrossLingua Singing Intelligence (CSI)**: translating sung lyrics so they stay singable on the original melody. Contains the STIR schema, the MLCE v1 constraint engine, an evaluation harness, and the scripts for the Phase 2 H1 experiment.

**Status:** research code. All 74 tests pass, but only on synthetic or stubbed inputs. No real audio, singing model, live LLM call or human ratings have been used yet. See "Known limits" below.

## Layout

```
src/csi/
  metrics.py          F0 / onset / WER / CER / alignment metrics, Krippendorff alpha
  bradley_terry.py    system ranking and lambda fit from pairwise preferences
  baselines.py        B0-B2 baselines (B3 is MLCE)
  syllables.py        syllabifier: Spanish rules; English via a CMUdict-format lexicon (rule-based guess if absent)
  langid.py           trainable character n-gram language ID (+ optional langdetect adapter)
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
| 3. Rater sheets | `csi-pairs results.json --manifest manifest_src.json --raters 3` | blinded `rater_*.csv` + private `pairs_key.json` |
| 4. Rate | raters fill the `preference` column (A, B or tie) | |
| 5. Fit weights | `csi-ratings pairs/pairs_key.json pairs/rater_*.csv --out weights.json` | lambda weights; falls back to equal weights if the fit does not beat them on held-out pairs |
| 6. Analyze H1 | `csi-analyze ratings.csv --out report/` | paired B3 vs B0/B1/B2, Holm-corrected, with CIs and slices |

Manifest format: see `examples/manifest_src.json` and the docstring at the top of `src/csi/cli/run_manifest.py`.

Try it without any API: `csi-run examples/manifest.json --out /tmp/results.json --csv /tmp/results.csv` and `python examples/smoke_test.py`.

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

- English syllables are guesses unless you supply a lexicon (`--lexicon`); words missing from it fall back to the guess (`csi.syllables.lexicon_misses` lists them). ARPAbet syllable boundaries use a standard maximal-onset rule, not a gold-standard syllabification.
- Language ID was only tested on a tiny hand-written corpus (40 lines per language, 10 held-out lines); fit it on a real corpus and check it on held-out lyrics before real runs. The stopword heuristic remains the default when no profile is given.
- `SentenceTransformerEmbedder` and `LangdetectLangID` are untested; without an embedder, back-translation similarity is lexical and penalizes paraphrase.
- LLM judge and fluency scorers are unvalidated against human ratings.
- `csi-analyze` uses a two-way bootstrap, not a mixed-effects model; run one before publication.
- The Claude API adapter has not been run against the live service; try one phrase and inspect `llm_cache/`.
- No candidate synthesizer is documented to support Spanish singing (Phase 0 gate G1).
