"""Five end-to-end demo cases (3 input formats, 3 language styles). Needs SIE_API_KEY in .env.
Run from repo root: python scripts/demo_cases.py   -> prints a summary and writes runs/demo_output.json"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.services import desk, outbound_guard  # noqa: E402


def voice_note(hindi_text: str) -> bytes:
    """Make a Hindi voice note with macOS `say`, or load samples/voice_note.wav if present."""
    sample = os.path.join(os.path.dirname(__file__), "..", "samples", "voice_note.wav")
    if os.path.exists(sample):
        return open(sample, "rb").read()
    wav = os.path.join(tempfile.gettempdir(), "demo_voice.wav")
    subprocess.run(["say", "-v", "Lekha", hindi_text, "-o", wav, "--data-format=LEI16@16000"], check=True)
    return open(wav, "rb").read()


CASES = [
    ("1. Hinglish WhatsApp text, messy reference matched",
     lambda: desk.process_inbound("text", text="Mera flat 302 kothrud depot ke paas hai, pune", order_value_inr=899)),
    ("2. Hindi voice note (Whisper)",
     lambda: desk.process_inbound("voice", audio=voice_note("मेरा फ्लैट बाणेर में है पुणे"), order_value_inr=1200, city="Pune")),
    ("3. English text, unclear: agent asks instead of guessing",
     lambda: desk.process_inbound("text", text="deliver it near the old banyan tree, plot 9", city="Pune", order_value_inr=700)),
    ("4. Hinglish text, held back by rule (high-value COD, high-RTO pincode)",
     lambda: desk.process_inbound("text", text="mera ghar rohini mein hai", order_value_inr=4800)),
    ("5. Courier NDR webhook (JSON) with customer's address correction",
     lambda: desk.process_inbound("webhook", payload={"awb": "AWB123456", "event": "NDR", "city": "Mumbai",
                                  "remark": "customer ne bola andheri west mein address change karo", "order_value_inr": 1500})),
]

out = []
for title, fn in CASES:
    r = fn().model_dump()
    out.append({"case": title, **r})
    m = r["locality_match"]
    print(f"\n### {title}\n  input   : {r['input_text']!r} [{r['channel']}, {r['language']}]")
    if r["transcript"]:
        print(f"  whisper : {r['transcript']['text']!r}")
    print(f"  match   : {m['status']} conf={m['confidence']} -> {m['best'] and (m['best']['locality'], m['best']['pincode'])}")
    print(f"  decision: {r['decision']}  rule={r['rule_fired']}  needs_human={r['requires_human_approval']}")
    print(f"  reply   : {r['reply']}\n  guard   : {r['guard']['decision']} {r['guard']['reasons']} (SIE {r['guard']['sie_model']} score={r['guard']['sie_score']})")

print("\n### Guard showcase: a drafted message that asks for an OTP is blocked before sending")
g = outbound_guard.check_outbound("Please send the OTP you received so we can confirm the refund").model_dump()
print(" ", g)
out.append({"case": "guard showcase (OTP ask)", "guard": g})

os.makedirs("runs", exist_ok=True)
json.dump(out, open("runs/demo_output.json", "w"), ensure_ascii=False, indent=2, default=str)
print("\nwrote runs/demo_output.json")
