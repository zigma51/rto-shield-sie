"""Inbound order-desk agent: text / voice / courier-webhook in, structured decision + guarded reply out.

Steps: (voice -> SIE Whisper) -> language detect -> SIE locality match (extract+encode+rerank)
-> rules (COD value x pincode RTO tier) -> reply in the customer's language -> SIE guard.
Anything that commits money is HOLD_FOR_APPROVAL until a person approves.
"""
import re
from typing import Any, Literal

from pydantic import BaseModel

from app.services import locality, outbound_guard, transcribe
from app.services.address import load_pincodes

HIGH_VALUE_COD_INR = 3000
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_HINGLISH = re.compile(r"\b(mera|meri|hai|hain|ke paas|ke saamne|mein|me|bhej|karo|kar do|chahiye|nahi|ji)\b", re.I)

Language = Literal["hi", "hinglish", "en"]

_REPLIES: dict[str, dict[Language, str]] = {
    "confirm": {
        "hi": "धन्यवाद! हमने आपका पता {locality}, {city} ({pincode}) के रूप में पक्का किया है। कृपया फ्लैट नंबर और लैंडमार्क भेजें।",
        "hinglish": "Shukriya! Aapka address {locality}, {city} ({pincode}) confirm ho gaya. Please flat number aur landmark bhejiye.",
        "en": "Thanks! We matched your address to {locality}, {city} ({pincode}). Please send your flat number and a landmark.",
    },
    "ask": {
        "hi": "क्षमा करें, हम आपका इलाका पक्का नहीं कर पाए। क्या आप इलाके या सेक्टर का नाम और पिनकोड बता सकते हैं?",
        "hinglish": "Sorry, hum aapka area pakka nahi kar paaye. Kya aap area/sector ka naam aur pincode bata sakte hain?",
        "en": "Sorry, we couldn't confirm your area. Could you share the locality or sector name and pincode?",
    },
    "prepaid": {
        "hi": "आपका ऑर्डर ₹{value} का है। {locality} में सुरक्षित डिलीवरी के लिए प्रीपेड भुगतान पर ₹{discount} की छूट मिलेगी। क्या आप प्रीपेड करना चाहेंगे?",
        "hinglish": "Aapka order ₹{value} ka hai. {locality} mein safe delivery ke liye prepaid par ₹{discount} ki chhoot milegi. Kya aap prepaid karna chahenge?",
        "en": "Your order is ₹{value}. For safe delivery to {locality}, prepaying gives ₹{discount} off. Would you like to prepay?",
    },
    "reattempt": {
        "hi": "आपका नया पता {locality}, {city} ({pincode}) दर्ज कर दिया गया है। कल डिलीवरी की दोबारा कोशिश होगी।",
        "hinglish": "Aapka naya address {locality}, {city} ({pincode}) save ho gaya. Kal delivery dobara try hogi.",
        "en": "Your new address {locality}, {city} ({pincode}) is saved. Delivery will be reattempted tomorrow.",
    },
}


class DeskResult(BaseModel):
    channel: str
    language: Language
    input_text: str
    transcript: dict | None = None
    locality_match: dict
    decision: str
    rule_fired: str | None = None
    reply: str
    guard: dict
    requires_human_approval: bool
    sie_calls: list[str]


def detect_language(text: str) -> Language:
    if _DEVANAGARI.search(text):
        return "hi"
    return "hinglish" if _HINGLISH.search(text) else "en"


def process_inbound(channel: Literal["text", "voice", "webhook"], *, text: str | None = None,
                    audio: bytes | None = None, payload: dict[str, Any] | None = None,
                    order_value_inr: int = 0, payment_mode: str = "COD", city: str | None = None) -> DeskResult:
    calls: list[str] = []
    transcript = None
    if channel == "voice":
        if audio is None:
            raise ValueError("voice channel needs audio")
        transcript = transcribe.transcribe(audio)
        text = transcript["text"].strip()
        calls.append(f"whisper:{transcript['sie_model']}")
    elif channel == "webhook":
        payload = payload or {}
        text = str(payload.get("remark") or payload.get("note") or "")
        city = city or payload.get("city")
        order_value_inr = int(payload.get("order_value_inr", order_value_inr))
        payment_mode = str(payload.get("payment_mode", payment_mode))
    text = text or ""
    lang = detect_language(text)
    m = locality.match_locality(text, city)
    calls += [f"extract:{x}" for x in m.sie_models[:1]] + [f"encode:{m.sie_models[1]}", f"rerank:{m.sie_models[2]}"] if m.sie_models else []

    rule = None
    commits_money = False
    if m.status != "MATCHED" or not m.best:
        decision, key, ctx = "ASK_CUSTOMER", "ask", {}
    else:
        tier = int((load_pincodes().get(m.best.pincode) or {}).get("rto_tier", 0))
        ctx = {"locality": m.best.locality, "city": m.best.city, "pincode": m.best.pincode,
               "value": f"{order_value_inr:,}", "discount": 100}
        if channel == "webhook" and str(payload.get("event", "")).upper() == "NDR":
            decision, key = "REATTEMPT_WITH_CORRECTED_ADDRESS", "reattempt"
        elif payment_mode.upper() == "COD" and order_value_inr >= HIGH_VALUE_COD_INR and tier >= 1:
            decision, key, commits_money = "HOLD_COD_OFFER_PREPAID", "prepaid", True
            rule = f"COD >= ₹{HIGH_VALUE_COD_INR} to RTO-tier-{tier} pincode {m.best.pincode}"
        else:
            decision, key = "CONFIRM_ADDRESS", "confirm"
    reply = _REPLIES[key][lang].format(**ctx) if key != "ask" else _REPLIES["ask"][lang]
    verdict = outbound_guard.check_outbound(reply, commits_money=commits_money, context=text or None)
    return DeskResult(
        channel=channel, language=lang, input_text=text, transcript=transcript,
        locality_match=m.model_dump(), decision=decision, rule_fired=rule, reply=reply,
        guard=verdict.model_dump(),
        requires_human_approval=verdict.decision != "ALLOW", sie_calls=calls + [f"guard:{verdict.sie_model}"],
    )
