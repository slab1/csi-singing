"""LLM adapter with an on-disk cache, so every raw model output is stored and
evaluation is reproducible even if regeneration is not (Phase 2 plan, risk table).

- CachedLLM is a callable `prompt -> str`, matching the `llm` interface used by
  csi_eval/baselines.py. Cache key = hash of (model, system, temperature, max_tokens, prompt, tag).
- AnthropicBackend calls the Claude Messages API (anthropic SDK, imported lazily).
  Auth: ANTHROPIC_API_KEY environment variable (SDK default).
- `temperature` is optional and only sent when you set it. Candidate diversity comes
  mainly from different prompt variants, not sampling settings.
"""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path

SYSTEM = ("You translate song lyrics. Reply with ONLY the translated lyric as a single line: "
          "no quotes, no notes, no explanations.")


DEFAULT_MODEL = os.environ.get("CSI_LLM_MODEL", "claude-sonnet-4-5-20250929")


class AnthropicBackend:
    def __init__(self, model: str | None = None, retries=3):
        import anthropic  # lazy: not needed for tests / dry runs
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.retries = (model or DEFAULT_MODEL), retries
        self.last_usage = None

    def complete(self, prompt, system, max_tokens, temperature):
        kw = dict(model=self.model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": prompt}])
        if temperature is not None:
            kw["temperature"] = temperature
        for attempt in range(self.retries):
            try:
                msg = self.client.messages.create(**kw)
                u = getattr(msg, "usage", None)
                self.last_usage = ({"input_tokens": getattr(u, "input_tokens", None),
                                    "output_tokens": getattr(u, "output_tokens", None)}
                                   if u is not None else None)
                return "".join(b.text for b in msg.content if b.type == "text")
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)


def clean(text: str) -> str:
    line = next((l for l in text.strip().splitlines() if l.strip()), "")
    return line.strip().strip('"“”«»\'').strip()


class CachedLLM:
    def __init__(self, backend, cache_dir="llm_cache", model: str | None = None,
                 system=SYSTEM, max_tokens=200, temperature=None):
        self.backend, self.model, self.system = backend, (model or DEFAULT_MODEL), system
        self.max_tokens, self.temperature = max_tokens, temperature
        self.dir = Path(cache_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    def _key(self, prompt, tag):
        blob = json.dumps([self.model, self.system, self.temperature, self.max_tokens, prompt, tag],
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, prompt, tag=""):
        path = self.dir / f"{self._key(prompt, tag)}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text())["response"]
        t0 = time.monotonic()
        raw = self.backend.complete(prompt, self.system, self.max_tokens, self.temperature)
        latency_s = round(time.monotonic() - t0, 4)
        out = clean(raw)
        rec = {"model": self.model, "prompt": prompt, "tag": tag, "raw": raw,
               "response": out, "latency_s": latency_s, "ts": time.time()}
        usage = getattr(self.backend, "last_usage", None)
        if usage:
            rec["usage"] = usage
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        self.misses += 1
        return out
