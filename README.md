# CSI Studio (React & Express Full-Stack Application)

Cross-Lingual Singing Translation Studio (STIR v0.1 & MLCE v1).

## Features
- **Audio Pipeline Studio**: Upload vocal/song mix audio, configure tempo, source/target languages, rights attestation with copyright guard enforcement, F0 tracking options, REFFLY revise rounds, and synthesizer backends.
- **Interactive STIR v0.1 & Scoreboard Inspector**: Inspect extracted melody notes, phrase alignment, interactive piano roll canvas, audio stems & synthesized render players with objective F0 scoreboard metrics.
- **MLCE Lyric Workbench**: Rank and score candidate lyric lines against duration/pitch constraints, syllable budget, required concepts, and source negation.


## Research toolbox
The command-line research pipeline (candidate generation, MLCE ranking, weight sensitivity, Phase 0 gates, G1 harness) is documented in [docs/CSI_Toolbox.md](docs/CSI_Toolbox.md). Install with `pip install -e ".[dev,server]"`.
