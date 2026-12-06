import json, sys
from csi.cli import gen_candidates as gc
from csi.llm_adapter import CachedLLM, clean
from pathlib import Path
EX = Path(__file__).resolve().parent.parent / "examples"


class FakeBackend:
    def __init__(self): self.calls = 0
    def complete(self, prompt, system, max_tokens, temperature):
        self.calls += 1
        return f'"Nunca te dejaré {self.calls % 3}"\nextra commentary line'


def test_clean():
    assert clean('  "Hola mundo"\nnota: ...') == "Hola mundo"
    assert clean("") == ""


def test_cache_hits_and_reproducibility(tmp_path):
    b = FakeBackend(); llm = CachedLLM(b, cache_dir=tmp_path)
    r1 = llm("prompt A", tag="t"); r2 = llm("prompt A", tag="t")
    assert r1 == r2 and b.calls == 1 and llm.hits == 1 and llm.misses == 1
    llm("prompt A", tag="other"); assert b.calls == 2          # tag is part of the key
    llm2 = CachedLLM(FakeBackend(), cache_dir=tmp_path)         # fresh process, same cache
    assert llm2("prompt A", tag="t") == r1 and llm2.backend.calls == 0


def test_temperature_only_sent_when_set(tmp_path):
    seen = []
    class B:
        def complete(self, prompt, system, max_tokens, temperature): seen.append(temperature); return "x"
    CachedLLM(B(), cache_dir=tmp_path)("p"); CachedLLM(B(), cache_dir=tmp_path, temperature=0.7)("p")
    assert seen == [None, 0.7]


def test_generate_and_rank_end_to_end(tmp_path):
    out = tmp_path / "o.json"
    rc = gc.main([str(EX / "manifest_src.json"), "--out", str(out), "--cache-dir", str(tmp_path / "c"),
                  "--n-per-variant", "2"], backend=FakeBackend())
    assert rc == 0
    items = json.load(open(out))
    assert set(items[0]["baselines"]) == {"B0", "B1", "B2"} and items[0]["candidates"]
    from csi.cli import run_manifest as rm
    assert rm.main([str(out), "--out", str(tmp_path / "r.json")]) == 0   # output feeds the runner directly


def test_dry_run_makes_no_real_calls(tmp_path, capsys):
    rc = gc.main([str(EX / "manifest_src.json"), "--out", str(tmp_path / "x.json"), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "API calls would be made" in out
    assert "dry run: 0 API calls" not in out   # must count calls even if run twice
    assert not (tmp_path / "x.json").exists()


def test_dry_run_count_is_stable_across_runs(tmp_path, capsys):
    for _ in range(2):
        gc.main([str(EX / "manifest_src.json"), "--out", str(tmp_path / "x.json"), "--dry-run"])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("dry run:")]
    assert len(lines) == 2 and lines[0] == lines[1]
