# OWNER: A
"""Simulated hosted payment page and completion callback endpoints."""
import html
import json
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.models import PayCompleteRequest, PaymentEvent, PaymentWebhookResponse
from app.repo import get_repo
from app.routers.webhooks import webhook_payment
from app.security import sign
from app.services import timeline
from app.services.demo_templates import DEFAULT_POLICY

router = APIRouter()


@router.get("/pay/{link_id}", response_class=HTMLResponse)
def payment_page(link_id: str) -> HTMLResponse:
    """Render the simulated test-payment page for link_id."""
    repo = get_repo()
    link = repo.get_payment_link(link_id)
    if link is None:
        raise HTTPException(status_code=404, detail="Payment link not found")

    order = repo.get_order(link["order_id"])
    policy = (repo.get_policy(order.merchant_id) if order is not None else None) or DEFAULT_POLICY

    safe_merchant = html.escape(policy.merchant_name)
    safe_order_id = html.escape(str(link["order_id"]))
    safe_amount = html.escape(str(link["amount_inr"]))
    js_link_id = json.dumps(link_id)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Test payment</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      background: #f9fafb;
      color: #111827;
      margin: 0;
      padding: 2rem 1rem;
    }}
    main {{
      max-width: 28rem;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #d1d5db;
      border-radius: 0.75rem;
      padding: 1.5rem;
    }}
    .notice {{
      background: #fef3c7;
      color: #78350f;
      border: 1px solid #f59e0b;
      border-radius: 0.5rem;
      padding: 0.75rem;
      margin: 1rem 0;
      font-weight: 600;
    }}
    .actions {{
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-top: 1.25rem;
    }}
    button {{
      font-size: 1rem;
      font-weight: 600;
      padding: 0.75rem 1rem;
      border-radius: 0.5rem;
      border: 2px solid transparent;
      cursor: pointer;
    }}
    button:focus-visible {{
      outline: 3px solid #1d4ed8;
      outline-offset: 2px;
    }}
    .pay {{
      background: #15803d;
      color: #ffffff;
    }}
    .fail {{
      background: #b91c1c;
      color: #ffffff;
    }}
    #result {{
      margin-top: 1rem;
      min-height: 1.5rem;
      font-weight: 600;
    }}
  </style>
</head>
<body>
  <main>
    <h1>{safe_merchant}</h1>
    <p>Order: <strong>{safe_order_id}</strong></p>
    <p>Amount due: <strong>₹{safe_amount}</strong></p>
    <div class="notice" role="note">SIMULATED payment &mdash; no real money is charged.</div>
    <div class="actions">
      <button type="button" class="pay" id="btn-pay">Pay ₹{safe_amount} (simulated)</button>
      <button type="button" class="fail" id="btn-fail">Fail payment</button>
    </div>
    <div id="result" role="status" aria-live="polite"></div>
  </main>
  <script>
    const linkId = {js_link_id};
    const resultEl = document.getElementById("result");
    async function submitOutcome(outcome) {{
      resultEl.textContent = "Processing...";
      try {{
        const res = await fetch(`/api/pay/${{encodeURIComponent(linkId)}}/complete`, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ outcome }}),
        }});
        const data = await res.json();
        resultEl.textContent = data.ok
          ? `Payment status: ${{data.payment_status || outcome}}`
          : "Payment could not be processed.";
      }} catch (err) {{
        resultEl.textContent = "Network error while completing simulated payment.";
      }}
    }}
    document.getElementById("btn-pay").addEventListener("click", () => submitOutcome("SUCCESS"));
    document.getElementById("btn-fail").addEventListener("click", () => submitOutcome("FAILED"));
  </script>
</body>
</html>
"""
    return HTMLResponse(content=page, status_code=200)


@router.post("/api/pay/{link_id}/complete", response_model=PaymentWebhookResponse)
async def payment_complete(link_id: str, req: PayCompleteRequest) -> PaymentWebhookResponse:
    """Trigger a signed payment callback webhook for link_id."""
    repo = get_repo()
    link = repo.get_payment_link(link_id)
    if link is None:
        raise HTTPException(status_code=404, detail="Payment link not found")

    settings = get_settings()
    event = PaymentEvent(
        event_id=f"pay_{uuid.uuid4().hex[:10]}",
        link_id=link_id,
        status=req.outcome,
        amount_inr=int(link["amount_inr"]),
        ts=timeline.now_iso(),
    )
    body = event.model_dump_json().encode()
    sig = sign(body, settings.payment_webhook_secret)

    async def _receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/webhooks/payment",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-rto-signature", sig.encode()),
        ],
    }
    return await webhook_payment(Request(scope, receive=_receive))
