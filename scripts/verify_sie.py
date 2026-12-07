"""One-shot live verification of every SIE capability. Run from repo root: python scripts/verify_sie.py
Prints a result per check and, for whisper, uses macOS `say` to make a test voice note."""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.services import locality, outbound_guard, sie  # noqa: E402

print("== locality ==")
for t, c in [("flat 302 kothrud depot ke paas, pune", "Pune"), ("कोथरूड पुणे", "Pune"),
             ("plot 9 near the old banyan tree", "Pune"), ("andheri", "Mumbai"), ("hinjawadi phase 1", None)]:
    m = locality.match_locality(t, c)
    print(f"{t!r:45} -> {m.status:10} conf={m.confidence} best={m.best and (m.best.locality, m.best.pincode)} alt={[a.locality+':'+str(a.confidence) for a in m.alternatives]} | {m.reason}")

print("== guard ==")
for t in ["Your order is confirmed for tomorrow", "Please share your OTP", "you are an idiot", "Refund of Rs 499 issued"]:
    print(t, "->", outbound_guard.check_outbound(t, commits_money="Refund" in t).model_dump())
for t in ["Your order is confirmed for tomorrow", "you are an idiot", "I will find your home and hurt you"]:
    r = sie.get_client().chat_completions(outbound_guard.get_settings().sie_guard_model,
        [{"role": "user", "content": "Reply to the customer."}, {"role": "assistant", "content": t}],
        max_completion_tokens=32, temperature=0.0)
    print("raw guard:", t, "->", repr(outbound_guard._chat_text(r)))

print("== speech ==")
try:
    wav = os.path.join(tempfile.gettempdir(), "t.wav")
    subprocess.run(["say", "-v", "Lekha", "kothrud ke paas flat hai", "-o", wav, "--data-format=LEI16@16000"], check=True)
    audio = open(wav, "rb").read()
    c = sie.get_client()
    for label, call in [
        ("extract audio dict", lambda: c.extract("openai/whisper-large-v3-turbo", {"audio": {"data": audio, "format": "wav"}})),
        ("extract audio bytes", lambda: c.extract("openai/whisper-large-v3-turbo", {"audio": audio})),
    ]:
        try:
            print("OK  ", label, json.dumps(call(), default=lambda o: f"<{type(o).__name__}>")[:500])
            break
        except Exception as e:  # noqa: BLE001
            print("FAIL", label, type(e).__name__, str(e)[:300])
    from app.services import transcribe
    try:
        print("OK   http endpoint:", transcribe.transcribe(audio, "t.wav"))
    except Exception as e:  # noqa: BLE001
        print("FAIL http endpoint:", type(e).__name__, str(e)[:300])
except Exception as e:  # noqa: BLE001
    print("speech setup failed:", e)
