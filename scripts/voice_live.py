"""Live voice demo: speak into the microphone, SIE Whisper transcribes, the desk agent decides and replies.

    pip install sounddevice            # one-off (needs numpy, already installed with the backend deps)
    python scripts/voice_live.py                       # records 6 s, defaults: Pune, Rs 1200
    python scripts/voice_live.py --seconds 8 --city Mumbai --value 4800
    python scripts/voice_live.py --file my_note.wav    # skip the mic, use an existing WAV/OGG/MP3/M4A
    python scripts/voice_live.py --no-speak            # do not read the reply aloud

The agent's reply is spoken back with the macOS `say` command (Lekha for Hindi/Hinglish, Samantha for English).

macOS asks once for microphone permission for your terminal / VS Code: allow it.
Say something like: "Mera flat Baner mein hai, Pune" or in Hindi: "मेरा फ्लैट कोथरूड में है".
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.services import desk  # noqa: E402

SR = 16000


def record(seconds: int, path: str) -> bytes:
    import sounddevice as sd  # imported here so --file works without it

    print(f"Recording {seconds}s. Speak now...")
    for i in range(3, 0, -1):
        print(f"  {i}...", flush=True)
        time.sleep(0.6)
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="int16")
    for s in range(seconds, 0, -1):
        print(f"  recording... {s}", flush=True)
        time.sleep(1)
    sd.wait()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(audio.tobytes())
    print("Done recording.")
    return open(path, "rb").read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=6)
    ap.add_argument("--city", default="Pune")
    ap.add_argument("--value", type=int, default=1200, help="order value in INR")
    ap.add_argument("--file", help="use this audio file instead of the microphone")
    ap.add_argument("--no-speak", action="store_true", help="do not read the reply aloud")
    a = ap.parse_args()

    if a.file:
        audio = open(a.file, "rb").read()
    else:
        audio = record(a.seconds, os.path.join("runs", "voice_live.wav"))

    print("\nSending to SIE (Whisper -> locality match -> guard)...")
    r = desk.process_inbound("voice", audio=audio, order_value_inr=a.value, city=a.city).model_dump()
    m = r["locality_match"]
    print(f"\n  whisper : {r['transcript']['text']!r}" if r["transcript"] else "\n  whisper : (none)")
    print(f"  language: {r['language']}")
    print(f"  match   : {m['status']} conf={m['confidence']} -> {m['best'] and (m['best']['locality'], m['best']['pincode'])}")
    print(f"  decision: {r['decision']}  rule={r['rule_fired']}  needs_human={r['requires_human_approval']}")
    print(f"  reply   : {r['reply']}")
    print(f"  guard   : {r['guard']['decision']} {r['guard']['reasons']}")

    if not a.no_speak and r["reply"] and shutil.which("say"):
        voice = "Samantha" if r["language"] == "en" else "Lekha"
        print(f"\n  speaking the reply ({voice})...")
        subprocess.run(["say", "-v", voice, r["reply"]], check=False)


if __name__ == "__main__":
    main()
