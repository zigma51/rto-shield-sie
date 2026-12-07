# OWNER: A
"""Webhook signature helpers (HMAC-SHA256, hex)."""
import hashlib
import hmac


def sign(raw_body: bytes, secret: str) -> str:
    """Return the hex HMAC-SHA256 of raw_body."""
    return hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()


def verify_signature(raw_body: bytes, header_value: str | None, secret: str) -> bool:
    """Constant-time check of the X-RTO-Signature header."""
    if not header_value:
        return False
    return hmac.compare_digest(sign(raw_body, secret), header_value)
