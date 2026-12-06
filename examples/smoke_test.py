"""Dev-set smoke test: runs B0-B3 on a few phrases with a STUB LLM and prints the
full candidate table (filter reasons + scorer values).

The stub outputs are hand-written. This checks WIRING and THRESHOLD behaviour only;
it says nothing about real system quality. Replace stub_llm with a real client later.

Usage: python3 smoke_test.py [--csv out.csv]
"""
import sys, csv
from csi import baselines as bl
from csi.mlce import PhraseSpec, Note, hard_filters, score_all, rank
from csi.syllables import count_syllables

def mk(durs, weights):
    t, out = 0.0, []
    for d, w in zip(durs, weights):
        out.append(Note(t, t + d, w)); t += d
    return out

PHRASES = [
    dict(src="I will never leave you", durs=[0.4] * 6, w=[1, .25, .5, .25, .8, .25],
         concepts=["nunca"], neg=True,
         b0=["Nunca te voy a dejar nunca jamas", "Nunca te dejaré", "Jamás te voy a dejar"], b1="Nunca te dejare yo",
         b2=["Nunca te dejare mas", "Nunca te dejaré"],
         b3=["Nunca te dejaré", "Jamás te dejaré yo", "Nunca te voy a dejar", "Te dejaré nunca más", "Yo nunca te abandonaré"]),
    dict(src="my heart is yours", durs=[0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.8], w=[1, .25, .8, .25, .5, .25, 1],
         concepts=["corazón"], neg=False,
         b0=["Mi corazón es tuyo", "Mi corazón te pertenece"], b1="Mi corazón es tuyo hoy",
         b2=["Mi corazón es tuyo"],
         b3=["Mi corazón es tuyo", "Mi corazón te pertenece", "Es tuyo mi corazón", "El corazón que te doy", "Mi corazón ya es tuyo"]),
    dict(src="tonight the stars are shining bright", durs=[0.25] * 8, w=[1, .25, .5, .25, .8, .25, .5, .25],
         concepts=["estrellas"], neg=False,
         b0=["Esta noche las estrellas brillan con mucha fuerza", "Hoy brillan las estrellas"],
         b1="Hoy las estrellas brillan mucho", b2=["Esta noche las estrellas brillan"],
         b3=["Hoy las estrellas brillan", "Esta noche brillan estrellas", "Las estrellas brillan ya", "Brillan las estrellas hoy", "Noche de estrellas brillando"]),
]

def stub_llm(prompt):
    for p in PHRASES:
        if p["src"] in prompt:
            if prompt.startswith("Translate this") and "melody" not in prompt:
                p["_b0"] = p.get("_b0", -1) + 1
                return p["b0"][p["_b0"] % len(p["b0"])]
            if "melody with" in prompt:
                return p["b1"]
            if "Revise minimally" in prompt:
                p.setdefault("_k", 0); i = min(p["_k"], len(p["b2"]) - 1); p["_k"] += 1
                return p["b2"][i]
    raise RuntimeError("stub has no answer for prompt")

syl = lambda text, lang: count_syllables(text, lang)

rows = []
for p in PHRASES:
    notes = mk(p["durs"], p["w"])
    spec = PhraseSpec(notes, "es", required_concepts=[], source_negated=p["neg"])  # concepts checked separately below
    spec_c = PhraseSpec(notes, "es", required_concepts=[], source_negated=p["neg"])
    ph = bl.Phrase(p["src"], len(notes), len(notes), "en", "es")
    p["_k"] = 0; p["_b0"] = -1
    outs = {"B0": bl.b0(ph, stub_llm, syl), "B1": bl.b1(ph, stub_llm), "B2": bl.b2(ph, stub_llm, syl)}
    res = rank(p["b3"], spec_c, semantic_fn=None, naturalness_fn=None)
    outs["B3"] = res["selected"]["text"] if res["selected"] else None
    for sys_name, text in outs.items():
        if text is None:
            rows.append([p["src"], sys_name, "(none passed)", "", "", "", "", "", "escalate"]); continue
        why = hard_filters(text, spec)
        sc = score_all(text, spec)
        g = lambda d: "-" if sc[d][0] is None else f"{sc[d][0]:.2f}"
        rows.append([p["src"], sys_name, text, f"{count_syllables(text,'es')}/{len(notes)}",
                     "; ".join(why) or "pass", g("singability"), g("phonetic"), g("prosody"),
                     ("escalate:" + ",".join(res["escalation_reasons"])) if sys_name == "B3" and res["escalate"] else ""])
    n_rej = sum(r["status"] == "rejected_hard" for r in res["records"])
    print(f"[B3] '{p['src']}': {len(res['records'])} candidates, {n_rej} hard-rejected, escalate={res['escalate']} {res['escalation_reasons']}")

hdr = ["source", "system", "output", "syl/notes", "hard_filters", "sing", "phon", "pros", "note"]
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
print()
for r in [hdr] + rows:
    print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))

if "--csv" in sys.argv:
    path = sys.argv[sys.argv.index("--csv") + 1]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([hdr] + rows)
    print("\nwrote", path)
