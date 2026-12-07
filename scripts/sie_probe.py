"""Live check of every SIE call this project makes. Run: SIE_API_KEY=... python scripts/sie_probe.py
Prints raw result shapes so locality/guard/transcribe parsing can be confirmed against the real API."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from sie_sdk import SIEClient  # noqa: E402

from app.config import get_settings  # noqa: E402

s = get_settings()
c = SIEClient(s.sie_base_url) if s.sie_base_url else SIEClient(api_key=s.sie_api_key)


def show(name, fn):
    try:
        r = fn()
        print(f"OK   {name}: {json.dumps(r, default=lambda o: f'<{type(o).__name__}>')[:600]}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name}: {type(e).__name__}: {e}")


show("encode", lambda: {k: type(v).__name__ for k, v in c.encode(s.sie_embed_model, {"text": "kothrud pune"}).items()})
show("score", lambda: c.score(s.sie_rerank_model, {"text": "kothrud"}, [{"text": "Kothrud, Pune"}, {"text": "Powai, Mumbai"}]))
show("extract(ner)", lambda: c.extract(s.sie_extract_model, {"text": "flat 302 kothrud depot ke paas pune"}, labels=["locality", "landmark", "city"]))
show("generate(guard)", lambda: c.generate(s.sie_guard_model, "you are an idiot", max_new_tokens=32, temperature=0.0))
show("list_models", lambda: [m.get("name") if isinstance(m, dict) else getattr(m, "name", str(m)) for m in c.list_models()][:60])
