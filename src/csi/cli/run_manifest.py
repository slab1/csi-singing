#!/usr/bin/env python3
"""Run MLCE v1 (hard filters + scorers + ranking) on a phrase manifest.

Manifest (JSON list). Per phrase:
  id                 str
  lang               target language, "es" or "en"
  notes              [{"start": s, "end": s, "beat_weight": 0..1}, ...]   OR   "durs": [..], "weights": [..]
  candidates         [str, ...]   candidate target lyrics (from your LLM / baselines)
  budget             optional int (default = number of notes)
  required_concepts  optional [str]   lowercase tokens that must appear
  source_negated     optional bool
  source_conf        optional float   alignment confidence of the source phrase (default 1.0)

Usage:
  csi-run manifest.json --out results.json [--csv results.csv] [--epsilon 0.15]
Semantic/naturalness scorers run only with --llm-scorers (needs ANTHROPIC_API_KEY; manifest items need
'src' and 'src_lang'). Without it those dimensions are null and contribute 0 to the total.
--judge adds an LLM meaning rating; --embedder adds cross-lingual embedding similarity.
"""
import sys, os, json, csv, argparse
from csi.mlce import PhraseSpec, Note, rank, default_langid


def build_notes(item):
    if "notes" in item:
        return [Note(n["start"], n["end"], n.get("beat_weight", 0.5), n.get("pitch_midi")) for n in item["notes"]]
    t, out = 0.0, []
    weights = item.get("weights") or [0.5] * len(item["durs"])
    pitches = item.get("pitches") or [None] * len(item["durs"])
    for d, w, p in zip(item["durs"], weights, pitches):
        out.append(Note(t, t + d, w, p)); t += d
    return out


def validate(item):
    errs = []
    for k in ("id", "lang", "candidates"):
        if k not in item:
            errs.append(f"missing '{k}'")
    if "notes" not in item and "durs" not in item:
        errs.append("need 'notes' or 'durs'")
    if item.get("lang") not in (None, "es", "en"):
        errs.append("lang must be 'es' or 'en'")
    if "durs" in item and "weights" in item and len(item["durs"]) != len(item["weights"]):
        errs.append("durs/weights length mismatch")
    if "durs" in item and "pitches" in item and len(item["durs"]) != len(item["pitches"]):
        errs.append("durs/pitches length mismatch")
    return errs


def main(argv=None, backend=None, embed_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv")
    ap.add_argument("--stir", help="optional path to write a full STIR v0.1 JSON document")
    ap.add_argument("--song-id", default="song1", help="song_id used in STIR output")
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--llm-scorers", action="store_true",
                    help="add semantic (back-translation) + naturalness scorers via the LLM adapter")
    ap.add_argument("--judge", action="store_true", help="also use the LLM meaning-preservation judge")
    ap.add_argument("--embedder", help="sentence-transformers model name for cross-lingual embeddings")
    ap.add_argument("--lexicon", help="CMUdict-format pronunciation file: dictionary syllables + stress for English")
    ap.add_argument("--langid", help="profile.json from `csi-langid fit` (replaces the stopword heuristic)")
    ap.add_argument("--weights", help="weights.json from import_ratings.py (uses weights_to_use + its standardizer)")
    ap.add_argument("--model", default=os.environ.get("CSI_LLM_MODEL", "claude-sonnet-4-5-20250929"))
    ap.add_argument("--cache-dir", default="llm_cache")
    a = ap.parse_args(argv)

    if a.lexicon:
        from csi.syllables import EnglishLexicon, set_default_lexicon
        set_default_lexicon(EnglishLexicon.from_cmudict_file(a.lexicon))
    langid = default_langid
    if a.langid:
        from csi.langid import CharNgramLangID
        langid = CharNgramLangID.load(a.langid)
    weights = std = None
    if a.weights:
        from csi.mlce import Standardizer, DIMS
        wj = json.load(open(a.weights))
        weights = {d: wj["weights_to_use"].get(d, 0.0) for d in DIMS}
        std = Standardizer(); std.mu, std.sd = wj["standardizer"]["mu"], wj["standardizer"]["sd"]
    sem_llm = nat_llm = None
    if a.llm_scorers:
        from csi.llm_adapter import CachedLLM, AnthropicBackend
        backend = backend or AnthropicBackend(a.model)
        sem_llm = CachedLLM(
            backend, cache_dir=a.cache_dir, model=a.model, max_tokens=200,
            system=("You translate and review song lyrics. For rating requests reply with only a number; "
                    "for translation requests reply with only the translated line."),
        )
        nat_llm = CachedLLM(
            backend, cache_dir=a.cache_dir, model=a.model, max_tokens=20,
            system="You are a careful native-speaker language reviewer. Follow the output format exactly.",
        )
        if a.embedder and embed_fn is None:
            from csi.semantic import SentenceTransformerEmbedder
            embed_fn = SentenceTransformerEmbedder(a.embedder)

    items = json.load(open(a.manifest))
    results, bad = [], False
    valid_items = []
    for it in items:
        errs = validate(it)
        if errs:
            print(f"[error] {it.get('id', '?')}: {'; '.join(errs)}", file=sys.stderr); bad = True
            continue
        valid_items.append(it)
        spec = PhraseSpec(build_notes(it), it["lang"], budget=it.get("budget"),
                          required_concepts=it.get("required_concepts", []),
                          source_negated=it.get("source_negated", False))
        sem_fn = nat_fn = None
        if a.llm_scorers:
            if "src" not in it or "src_lang" not in it:
                print(f"[error] {it['id']}: --llm-scorers needs 'src' and 'src_lang'", file=sys.stderr); bad = True
                continue
            from csi.semantic import SemanticScorer, NaturalnessScorer
            sem_fn = SemanticScorer(sem_llm, it["src"], it["src_lang"], it["lang"], embed_fn=embed_fn, use_judge=a.judge)
            nat_fn = NaturalnessScorer(nat_llm, it["lang"])
        res = rank(it["candidates"], spec, weights=weights, standardizer=std, langid=langid, semantic_fn=sem_fn, naturalness_fn=nat_fn,
                   epsilon=a.epsilon, source_conf=it.get("source_conf", 1.0))
        if sem_fn is not None:
            for rec in res["records"]:
                if rec["text"] in sem_fn.detail:
                    rec["semantic_detail"] = sem_fn.detail[rec["text"]]
        results.append({"id": it["id"], "escalate": res["escalate"], "escalation_reasons": res["escalation_reasons"],
                        "unfitted_standardizer": res["unfitted_standardizer"],
                        "relaxed": res["relaxed"], "strict_empty": res["strict_empty"],
                        "selected": res["selected"]["text"] if res["selected"] else None,
                        "records": res["records"]})
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=2, default=float)
    n_esc = sum(r["escalate"] for r in results)
    n_rel = sum(r["relaxed"] for r in results)
    n_rej = sum(rec["status"] == "rejected_hard" for r in results for rec in r["records"])
    n_all = sum(len(r["records"]) for r in results)
    print(f"{len(results)} phrases, {n_all} candidates, {n_rej} hard-rejected, {n_rel} relaxed, {n_esc} escalated -> {a.out}")
    if a.stir:
        from csi.stir import build_stir_document
        stir_doc = build_stir_document(valid_items, results, song_id=a.song_id)
        json.dump(stir_doc, open(a.stir, "w"), ensure_ascii=False, indent=2)
        print("wrote", a.stir)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "candidate", "status", "reasons", "semantic", "singability", "phonetic", "prosody", "naturalness", "total"])
            for r in results:
                for rec in r["records"]:
                    s = rec.get("scores", {})
                    fmt = lambda x: "" if x is None else f"{x:.3f}"
                    w.writerow([r["id"], rec["text"], rec["status"], "; ".join(rec["reasons"]),
                                fmt(s.get("semantic")), fmt(s.get("singability")), fmt(s.get("phonetic")),
                                fmt(s.get("prosody")), fmt(s.get("naturalness")), fmt(rec.get("total"))])
        print("wrote", a.csv)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
