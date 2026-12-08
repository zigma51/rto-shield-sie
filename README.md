# RTO Shield (SIE edition) — a COD order-confirmation agent for Indian e-commerce

> Superlinked has permission to republish this project as an example.

**Workflow:** An Indian D2C seller's ops team confirms cash-on-delivery orders by calling/WhatsApping customers, fixing messy addresses by hand and chasing failed deliveries. COD orders that fail delivery come back as RTO (return-to-origin), which is costly for sellers; today this is handled manually, one chat at a time.
**Input:** Hinglish/Hindi/English WhatsApp text, Hindi voice calls and voice notes, raw address strings (Roman + Devanagari), payment-gateway and courier (NDR) webhooks.
**Action:** Scores RTO risk, confirms or fixes the address, offers a prepaid alternative, replies in the customer's language, handles NDR reattempt/dispute — and emits structured JSON for every decision. Anything that commits money waits for a person to approve.
**Proof:** the live-run demo table below (reproduce with `python scripts/demo_cases.py`; raw output in `runs/demo_output.json`), a 38-address live eval (`python scripts/eval_locality.py`: 27/30 correct, 0 wrongly confirmed; see below) and 143 automated tests (`cd backend && pytest`).

*Closest existing product: Shiprocket NDR / COD-confirmation tooling. It sends templated confirmation messages; this agent understands free-text Hinglish, resolves messy locality references against a catalogue **with confidence and abstention**, and guards every outbound message.*

## Where SIE is used (real calls, not mentions)

| SIE capability | Model (configurable in `.env`) | Where in code | What it does |
|---|---|---|---|
| `extract` (NER) | `urchade/gliner_multi-v2.1` | `services/locality.py::extract_query` | Pulls locality/landmark spans out of mixed-script address text |
| `encode` (dense) | `BAAI/bge-m3` | `services/locality.py::match_locality` | Multilingual retrieval of candidate catalogue localities (Hindi, Devanagari, Roman) |
| `score` (rerank) | `Qwen/Qwen3-Reranker-0.6B` | `services/locality.py::match_locality` | Reranker probability → confidence; **MATCHED / AMBIGUOUS (ask) / NO_MATCH (refuse to guess)** |
| guard (`chat_completions`) | `Qwen/Qwen3Guard-Gen-4B` | `services/outbound_guard.py` | Checks every agent message before sending (customer message as context); `Unsafe` blocks, fail-closed if the guard is down; money-committing messages `HOLD_FOR_APPROVAL` |
| speech-to-text (`extract` audio) | `openai/whisper-large-v3-turbo` | `services/transcribe.py`, `POST /api/desk/process-voice` | Hindi voice notes → text → locality match |

The desk agent's replies are templated per language (no LLM key needed); SIE does retrieval, matching, guarding and transcription.
`GET /api/sie/status` reports whether SIE is configured; without a key the agent degrades to its deterministic rules and says so (`status: UNAVAILABLE`).

## Run it
```bash
cp .env.example .env        # add SIE_API_KEY (console.superlinked.com); GEMINI_API_KEY is optional and not needed for the demo
cd backend && python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt -r ../requirements-dev.txt
uvicorn app.main:app --reload     # memory mode, no cloud needed
pytest                              # includes SIE tests with a fake client
python ../scripts/sie_probe.py      # live check of every SIE call
```
Try it: `curl -X POST localhost:8000/api/sie/locality -H 'content-type: application/json' -d '{"raw":"flat 302 kothrud depot ke paas, pune"}'`

## Demo: five cases, three input formats, three language styles
Run `python scripts/demo_cases.py` (live SIE; output saved to `runs/demo_output.json`). Measured on the live API on 7 Dec 2026:

| # | Input | Language | What happens |
|---|---|---|---|
| 1 | WhatsApp text: "Mera flat 302 kothrud depot ke paas hai, pune" | Hinglish | Messy reference matched to **Kothrud 411038** (confidence 1.00); reply in Hinglish |
| 2 | Hindi **voice note** (Whisper) | Hindi | Transcribed, matched to **Baner 411045** (0.95); reply in Hindi |
| 3 | Text: "deliver it near the old banyan tree, plot 9" | English | **NO_MATCH (0.002): the agent asks** for locality/pincode instead of guessing |
| 4 | Text: "mera ghar rohini mein hai", COD ₹4,800 | Hinglish | Matched Rohini 110085; **held by rule** (COD ≥ ₹3,000 to RTO-tier-1 pincode): prepaid offer waits for human approval |
| 5 | **Courier NDR webhook (JSON)**: "andheri west mein address change karo" | Hinglish | Matched **Andheri West 400053**; reattempt scheduled; reply in Hinglish |

Plus: a drafted message asking for an OTP is **blocked** before sending, and the SIE guard blocks abusive text.

## Locality-matching eval (live SIE)
`python scripts/eval_locality.py` runs 38 hand-labelled messy addresses (English, Hinglish, Devanagari) through the full SIE pipeline (extract → encode → rerank). 30 have a known correct pincode; 8 should *not* be confirmed (no usable locality, or outside the catalogue). Run on 7 Dec 2026; per-case output is in `docs/eval_locality_output.txt`.

| | Result |
|---|---|
| Answerable cases confirmed with the correct pincode | **27 / 30 (90%)** |
| Answerable cases confirmed with a *wrong* pincode | **0** |
| Answerable cases where the agent asked instead of confirming | 3 |
| Unanswerable cases correctly not confirmed | **8 / 8** |
| Unanswerable cases falsely confirmed | 0 |

By language (answerable correct / total): English 11/12, Hinglish 9/10, Hindi 7/8.

The 3 misses all fell back to asking the customer rather than guessing: "near itpl main gate whitefield blr" (NO_MATCH), "lajpat nagar central market ke saamne, dilli" (NO_MATCH) and "अंधेरी वेस्ट, मुंबई" (AMBIGUOUS, rerank scores of the top candidates too close). We did not tune thresholds to these cases. Caveats: 38 cases is a small set, the catalogue is synthetic, and the cases were written by us.

## Honest limits
- The locality catalogue is **synthetic (23 localities)**, not India Post data; confidence thresholds (0.60 / margin 0.25) were set from a handful of live examples; the 38-case eval above was run afterwards and is small.
- Qwen3Guard-Gen often rates benign Hindi/Hinglish as "Controversial"; we **log** that tier and only **block on Unsafe**. A multilingual guard eval is future work.
- Voice quality depends on the recording; the demo's synthetic voice transcribed "बाणेर" as "बानेर" but still matched.
- Replies are templated (no Gemini key was available), so the agent's wording is fixed per language.
- WhatsApp, courier, payment and telephony are simulated.

## What is simulated
WhatsApp, courier, payment gateway and telephony are simulated (mock APIs, synthetic orders and a synthetic locality catalogue — `backend/app/data/localities.json`, not India Post data).

License: MIT
