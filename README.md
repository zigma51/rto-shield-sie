# RTO Shield (SIE edition) — a COD order-confirmation agent for Indian e-commerce

> Superlinked has permission to republish this project as an example.

**Workflow:** An Indian D2C seller's ops team confirms cash-on-delivery orders by calling/WhatsApping customers, fixing messy addresses by hand and chasing failed deliveries. ~25-30% of COD orders come back as RTO (return-to-origin); today it is done manually, one chat at a time.
**Input:** Hinglish/Hindi/English WhatsApp text, Hindi voice calls and voice notes, raw address strings (Roman + Devanagari), payment-gateway and courier (NDR) webhooks.
**Action:** Scores RTO risk, confirms or fixes the address, offers a prepaid alternative, replies in the customer's language, handles NDR reattempt/dispute — and emits structured JSON for every decision. Anything that commits money waits for a person to approve.
**Proof:** 140 automated tests (`cd backend && pytest`), an address eval (`backend/tests/address_eval.py`), and a locked decision log per order (timeline with actor + source labels).

*Closest existing product: Shiprocket NDR / COD-confirmation tooling. It sends templated confirmation messages; this agent understands free-text Hinglish, resolves messy locality references against a catalogue **with confidence and abstention**, and guards every outbound message.*

## Where SIE is used (real calls, not mentions)

| SIE capability | Model (configurable in `.env`) | Where in code | What it does |
|---|---|---|---|
| `extract` (NER) | `urchade/gliner_multi-v2.1` | `services/locality.py::extract_query` | Pulls locality/landmark spans out of mixed-script address text |
| `encode` (dense) | `BAAI/bge-m3` | `services/locality.py::match_locality` | Multilingual retrieval of candidate catalogue localities (Hindi, Devanagari, Roman) |
| `score` (rerank) | `Qwen/Qwen3-Reranker-0.6B` | `services/locality.py::match_locality` | Reranker probability → confidence; **MATCHED / AMBIGUOUS (ask) / NO_MATCH (refuse to guess)** |
| guard (`generate`) | `Qwen/Qwen3Guard-Gen-4B` | `services/outbound_guard.py` | Checks every agent message before sending; fail-closed; money-committing messages `HOLD_FOR_APPROVAL` |
| speech-to-text | `openai/whisper-large-v3-turbo` | `services/transcribe.py`, `POST /api/sie/voice-note` | Voice notes → text → locality match |

Gemini does the conversational planning; SIE does retrieval, matching, guarding and transcription.
`GET /api/sie/status` reports whether SIE is configured; without a key the agent degrades to its deterministic rules and says so (`status: UNAVAILABLE`).

## Run it
```bash
cp .env.example .env        # add SIE_API_KEY (console.superlinked.com) and GEMINI_API_KEY
cd backend && python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt -r ../requirements-dev.txt
uvicorn app.main:app --reload     # memory mode, no cloud needed
pytest                              # includes SIE tests with a fake client
python ../scripts/sie_probe.py      # live check of every SIE call
```
Try it: `curl -X POST localhost:8000/api/sie/locality -H 'content-type: application/json' -d '{"raw":"flat 302 kothrud depot ke paas, pune"}'`

## What is simulated
WhatsApp, courier, payment gateway and telephony are simulated (mock APIs, synthetic orders and a synthetic locality catalogue — `backend/app/data/localities.json`, not India Post data).

## Origin
Started from our earlier Google buildathon project (same core order pipeline); the SIE locality matching, outbound guard, voice-note path and this README are new for Infer-a-Thon.

License: MIT
