#!/usr/bin/env python3
"""Generate baseline outputs (B0-B2) and the B3 candidate pool for a phrase manifest.

Input manifest items need: id, lang (target), src (source lyric), src_lang, and notes/durs
(same as run_manifest.py). Output: same items plus
  "baselines": {"B0": ..., "B1": ..., "B2": ...}
  "candidates": [pool for MLCE]        <- feed the output file to run_manifest.py

Candidate pool = 3 prompt variants x --n-per-variant samples, de-duplicated.
NOTE: the pool prompts include the note/syllable budget (like B1). That is deliberate:
B3 vs B1 then isolates what the hard filters + scorers + ranking add, not what the
budget hint adds. Say so in the paper.

Usage:
  csi-gen manifest.json --out with_candidates.json --model claude-sonnet-4-5-20250929
  csi-gen manifest.json --out x.json --dry-run     # count calls, no API
"""
import sys, os, json, argparse, tempfile
from csi import baselines as bl
from csi.syllables import count_syllables, EnglishLexicon, set_default_lexicon
from csi.llm_adapter import CachedLLM, AnthropicBackend
from csi.cli.run_manifest import build_notes

VARIANTS = {
    "literal": ("Translate this {src} song lyric into {tgt}, staying as close to the literal meaning as "
                "possible, so it can be sung to {n_notes} notes. Aim for {budget} syllables.\n\n{text}"),
    "imagery": ("Translate this {src} song lyric into {tgt}, preserving its imagery and emotional intent "
                "even if the wording changes. It will be sung to {n_notes} notes; aim for {budget} syllables.\n\n{text}"),
    "compressed": ("Translate this {src} song lyric into {tgt} as briefly as possible without losing the key "
                   "idea. It will be sung to {n_notes} notes; use at most {budget} syllables.\n\n{text}"),
}


def pool(llm, phrase, n_per_variant):
    out = []
    for vname, tmpl in VARIANTS.items():
        for i in range(n_per_variant):
            prompt = tmpl.format(src=phrase.src_lang, tgt=phrase.tgt_lang, n_notes=phrase.n_notes,
                                 budget=phrase.n_syllables_budget, text=phrase.text)
            if i:
                prompt += f"\n(alternative {i})"
            out.append(llm(prompt, tag=vname))
    return [c for c in dict.fromkeys(out) if c]


class _Recorder:
    """Dry-run backend: counts calls, returns a placeholder."""
    def __init__(self): self.n, self.first = 0, None
    def complete(self, prompt, system, max_tokens, temperature):
        self.n += 1; self.first = self.first or prompt
        return f"dry run {self.n}"


def main(argv=None, backend=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("CSI_LLM_MODEL", "claude-sonnet-4-5-20250929"))
    ap.add_argument("--n-per-variant", type=int, default=4)
    ap.add_argument("--cache-dir", default="llm_cache")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revise-rounds", type=int, default=0,
                    help="run up to K REFFLY critique-and-revise rounds if no candidate passes hard filters")
    ap.add_argument("--lexicon", help="CMUdict-format file for English syllable counts (B0/B2 budgets)")
    a = ap.parse_args(argv)

    if a.lexicon:
        set_default_lexicon(EnglishLexicon.from_cmudict_file(a.lexicon))
    rec = _Recorder() if a.dry_run else None
    backend = rec or backend or AnthropicBackend(a.model)
    llm = CachedLLM(backend, cache_dir=a.cache_dir if not a.dry_run else tempfile.mkdtemp(prefix="csi_dry_"),
                    model=a.model, temperature=a.temperature)
    items = json.load(open(a.manifest))
    syl = lambda t, l: count_syllables(t, l)
    from csi.mlce import PhraseSpec, critique_and_revise
    for it in items:
        notes = build_notes(it)
        ph = bl.Phrase(it["src"], len(notes), it.get("budget") or len(notes), it["src_lang"], it["lang"])
        it["baselines"] = {"B0": bl.b0(ph, llm, syl), "B1": bl.b1(ph, llm), "B2": bl.b2(ph, llm, syl)}
        cands = pool(llm, ph, a.n_per_variant)
        if a.revise_rounds > 0 and not a.dry_run:
            spec = PhraseSpec(notes, it["lang"], budget=it.get("budget"),
                              required_concepts=it.get("required_concepts", []),
                              source_negated=it.get("source_negated", False))
            cands = critique_and_revise(
                cands, spec, llm, src_text=it["src"], src_lang=it["src_lang"], max_rounds=a.revise_rounds
            )
        it["candidates"] = cands
    if a.dry_run:
        print(f"dry run: {rec.n} API calls would be made for {len(items)} phrases "
              f"(~{rec.n / max(len(items), 1):.0f} per phrase, before cache hits)")
        print("first prompt:\n" + (rec.first or ""))
        return 0
    json.dump(items, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(f"{len(items)} phrases -> {a.out}  (cache hits {llm.hits}, new calls {llm.misses})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
