# OWNER: A
"""Default merchant policy and synthetic IncomingOrder demo templates."""
import random
import uuid

from app.models import (
    IncomingAddress,
    IncomingCustomer,
    IncomingOrder,
    LineItem,
    MerchantPolicy,
    Offer,
)
from app.services.timeline import now_iso

DEFAULT_POLICY = MerchantPolicy(
    merchant_id="kesar-demo",
    merchant_name="Kesar & Co. Ayurveda",
    thresholds={"medium": 0.35, "high": 0.60, "very_high": 0.85},
    allow_cod_bands=["LOW", "MEDIUM"],
    offers=[
        Offer(
            offer_id="PREPAID50",
            label="₹50 off if you pay online now",
            type="PREPAID_DISCOUNT",
            value_inr=50,
            min_band="MEDIUM",
        ),
        Offer(
            offer_id="PREPAID100",
            label="₹100 off if you pay online now",
            type="PREPAID_DISCOUNT",
            value_inr=100,
            min_band="HIGH",
        ),
        Offer(
            offer_id="PARTIAL199",
            label="Pay ₹199 now, rest on delivery",
            type="PARTIAL_COD",
            value_inr=199,
            min_band="HIGH",
        ),
    ],
    max_contact_attempts=3,
    quiet_hours={"start": "21:00", "end": "09:00", "tz": "Asia/Kolkata"},
    early_rto_enabled=True,
    early_rto_after_attempts=2,
    require_address_readback=True,
    ai_call_disclosure=(
        "Namaste! Main Kesar & Co. ki taraf se ek AI assistant bol rahi hoon, "
        "yeh call aapke order ki confirmation ke liye hai."
    ),
)

_RANDOM_CUSTOMERS: list[tuple[str, str, str]] = [
    ("Aarav Kulkarni", "+919800000003", "mr"),
    ("Neha Sharma", "+919800000004", "hi"),
    ("Rohan Iyer", "+919800000005", "en"),
    ("Ananya Nair", "+919800000006", "en"),
    ("Vikram Joshi", "+919800000007", "hi"),
    ("Meera Patil", "+919800000008", "mr"),
    ("Karan Malhotra", "+919800000009", "hi"),
    ("Sneha Banerjee", "+919800000010", "en"),
    ("Arjun Reddy", "+919800000011", "en"),
    ("Pooja Tiwari", "+919800000012", "hi"),
    ("Siddharth Rao", "+919800000013", "en"),
    ("Kavita Chawla", "+919800000014", "hi"),
]

_RANDOM_CITIES: list[tuple[str, str, str, str]] = [
    ("Pune", "411001", "Shivajinagar", "FC Road"),
    ("Mumbai", "400050", "Bandra West", "Hill Road"),
    ("Nagpur", "440010", "Dharampeth", "West High Court Road"),
    ("Delhi", "110024", "Lajpat Nagar", "Ring Road"),
    ("Bengaluru", "560034", "Koramangala", "80 Feet Road"),
    ("Jaipur", "302001", "MI Road", "Panch Batti"),
    ("Lucknow", "226010", "Gomti Nagar", "Vibhuti Khand"),
    ("Patna", "800001", "Boring Road", "Bailey Road"),
]

_RANDOM_BUILDINGS: list[str] = [
    "Green Park Residency",
    "Lotus Heights",
    "Surya Enclave",
    "Silver Oak Towers",
    "Gulmohar Terrace",
    "Narmada Apartments",
]

_RANDOM_LANDMARKS: list[str] = [
    "City Bus Stand",
    "Hanuman Mandir",
    "Metro Gate 2",
    "Central Park",
    "SBI Main Branch",
    "Apollo Pharmacy",
]

_RANDOM_SKUS: list[tuple[str, str, int]] = [
    ("NEEM-WASH-100", "Neem Tulsi Face Wash 100ml", 349),
    ("ROSE-MIST-100", "Kannauj Rose Water Mist 100ml", 499),
    ("ALOE-GEL-100", "Aloe Saffron Gel 100g", 899),
    ("KUM-OIL-30", "Kumkumadi Face Oil 30ml", 1499),
    ("ASHWA-SERUM-50", "Ashwagandha Night Repair Serum 50ml", 1999),
    ("ROYAL-KIT-01", "Royal Saffron Skincare Ritual Box", 2899),
]


def incoming_for(template: str, n: int) -> IncomingOrder:
    """Build a synthetic IncomingOrder for PRIYA_HERO, RAHUL_NDR_HERO, or RANDOM."""
    created_at = now_iso()
    event_id = f"evt_demo_{n}_{uuid.uuid4().hex[:6]}"

    if template == "PRIYA_HERO":
        return IncomingOrder(
            event_id=event_id,
            merchant_id="kesar-demo",
            merchant_order_id=f"KC-PRIYA-{n}",
            customer=IncomingCustomer(
                name="Priya Deshmukh",
                phone="+919800000001",
                preferred_language="hi",
            ),
            items=[
                LineItem(
                    sku="KUM-OIL-30",
                    name="Kumkumadi Face Oil 30ml",
                    qty=1,
                    price_inr=1499,
                )
            ],
            payment_mode="COD",
            order_value_inr=1499,
            address=IncomingAddress(
                raw="Near Ganesh temple, Kothrud, Pune 411038",
                city="Pune",
                pincode="411038",
            ),
            created_at=created_at,
        )

    if template == "RAHUL_NDR_HERO":
        return IncomingOrder(
            event_id=event_id,
            merchant_id="kesar-demo",
            merchant_order_id=f"KC-RAHUL-{n}",
            customer=IncomingCustomer(
                name="Rahul Verma",
                phone="+919800000002",
                preferred_language="hi",
            ),
            items=[
                LineItem(
                    sku="ALOE-GEL-100",
                    name="Aloe Saffron Gel 100g",
                    qty=1,
                    price_inr=899,
                )
            ],
            payment_mode="COD",
            order_value_inr=899,
            address=IncomingAddress(
                raw="Flat 302, Shanti Apartments, 14 MG Road, near Regal Square, Indore 452001",
                city="Indore",
                pincode="452001",
            ),
            created_at=created_at,
        )

    if template == "RANDOM":
        rng = random.Random(n)
        name, phone, lang = rng.choice(_RANDOM_CUSTOMERS)
        city, pincode, locality, street = rng.choice(_RANDOM_CITIES)
        sku, item_name, price = rng.choice(_RANDOM_SKUS)
        payment_mode = "COD" if rng.random() < 0.8 else "PREPAID"

        quality_roll = rng.random()
        if quality_roll < 0.5:
            flat_no = rng.randint(101, 908)
            building = rng.choice(_RANDOM_BUILDINGS)
            address = IncomingAddress(
                raw=f"Flat {flat_no}, {building}, {street}, {locality}, {city} {pincode}",
                city=city,
                pincode=pincode,
            )
        elif quality_roll < 0.8:
            landmark = rng.choice(_RANDOM_LANDMARKS)
            address = IncomingAddress(
                raw=f"Near {landmark}, {locality}, {city} {pincode}",
                city=city,
                pincode=pincode,
            )
        else:
            address = IncomingAddress(
                raw=f"{locality} {city}",
                city=city,
                pincode=None,
            )

        return IncomingOrder(
            event_id=event_id,
            merchant_id="kesar-demo",
            merchant_order_id=f"KC-RAND-{n}",
            customer=IncomingCustomer(
                name=name,
                phone=phone,
                preferred_language=lang,
            ),
            items=[LineItem(sku=sku, name=item_name, qty=1, price_inr=price)],
            payment_mode=payment_mode,
            order_value_inr=price,
            address=address,
            created_at=created_at,
        )

    raise ValueError(f"Unknown demo template: {template}")
