# CSI Studio (React & Express Full-Stack Application)

Cross-Lingual Singing Translation Studio (STIR v0.1 & MLCE v1).

## Features
- **Audio Pipeline Studio**: Upload vocal/song mix audio, configure tempo, source/target languages, rights attestation with copyright guard enforcement, F0 tracking options, REFFLY revise rounds, and synthesizer backends.
- **Interactive STIR v0.1 & Scoreboard Inspector**: Inspect extracted melody notes, phrase alignment, interactive piano roll canvas, audio stems & synthesized render players with objective F0 scoreboard metrics.
- **MLCE Lyric Workbench**: Rank and score candidate lyric lines against duration/pitch constraints, syllable budget, required concepts, and source negation.


## Research toolbox
The command-line research pipeline (candidate generation, MLCE ranking, weight sensitivity, Phase 0 gates, G1 harness) is documented in [docs/CSI_Toolbox.md](docs/CSI_Toolbox.md). Install with `pip install -e ".[dev,server]"`.

## Running the Studio against the real pipeline

```bash
pip install -e ".[server]"      # Python pipeline + API (csi-serve, port 8000)
npm ci
npm run dev:all                 # starts csi-serve and the Studio (UI + gateway, port 3000)
```

The Studio's Node server forwards `/api` and `/health` to the Python backend (`CSI_BACKEND_URL`, default
`http://127.0.0.1:8000`). If that backend is not running, the Studio falls back to **canned demo data** and the
header says "Demo data"; with the backend up it says "Live pipeline" and lists what the server really has
(ASR, synthesizer, separation). Without an ASR (`whisperx` or `faster-whisper`) transcripts are empty and render
intelligibility (CER/WER) shows "not measured"; without `ANTHROPIC_API_KEY` or supplied candidates there is nothing
to rank. The default synthesizer is a sine-wave development stand-in, not a singing model.

## Clip library (test recordings)

The Studio's **Clip Library** tab adds test clips by URL or upload, with the sung language, lyrics (one phrase per
line) and rights recorded, then runs the pipeline on a chosen clip (its rights and lyrics apply). Clips are stored
in `./clips` (override with `CSI_CLIPS_DIR`; the folder is git-ignored). URL downloads happen on the server, which
refuses non-http(s) and private/local addresses, caps size at 40 MB and audio at 120 s. With `ffmpeg` installed any
common format is converted to mono 16 kHz WAV; without it only WAV is accepted. Only add recordings you own, that are
licensed, or that are in the public domain.
