"""Live accuracy check for SIE locality matching. Run from repo root: python scripts/eval_locality.py

Needs SIE_API_KEY in .env. Every case is a hand-written messy address with a known answer.
`expect` is the correct pincode, or None when the right behaviour is to NOT confirm (ask the customer).
Prints a per-case table and a summary; writes runs/eval_results.json.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.services import locality  # noqa: E402

# (raw text, city hint or None, expected pincode or None, language tag)
CASES = [
    # --- answerable: English, spelling noise ---
    ("flat 12 kothrood pune near karve rd", "Pune", "411038", "en"),
    ("B-204 hinjawadi phase 2 pune", "Pune", "411057", "en"),
    ("house 5 vimaan nagar, pune", "Pune", "411014", "en"),
    ("room 7 lokhandwala complex andheri w mumbai", "Mumbai", "400053", "en"),
    ("hiranandani gardens, powai, mumbai", "Mumbai", "400076", "en"),
    ("3rd floor, hauz khaas village, delhi", "New Delhi", "110016", "en"),
    ("e-45 greater kailash part 1 delhi", "New Delhi", "110048", "en"),
    ("27th main road hsr layout bangalore", "Bengaluru", "560102", "en"),
    ("100ft road indira nagar bengaluru", "Bengaluru", "560038", "en"),
    ("near itpl main gate whitefield blr", "Bengaluru", "560066", "en"),
    ("btm 2nd stage near silk board", "Bengaluru", "560076", "en"),
    ("shivaji park dadar mumbai flat 8", "Mumbai", "400028", "en"),
    # --- answerable: Hinglish / Roman Hindi ---
    ("flat 302 kothrud depot ke paas, pune", "Pune", "411038", "hinglish"),
    ("baner road pe, balewadi ke najdik", "Pune", "411045", "hinglish"),
    ("aundh me ito chowk ke paas ghar hai", "Pune", "411007", "hinglish"),
    ("magarpatta road hadapsar side, pune", "Pune", "411028", "hinglish"),
    ("lajpat nagar central market ke saamne, dilli", "New Delhi", "110024", "hinglish"),
    ("kalkaji mandir ke piche, delhi", "New Delhi", "110019", "hinglish"),
    ("rohini sector 7 mein, delhi", "New Delhi", "110085", "hinglish"),
    ("malad east kurar gaon ke paas", "Mumbai", "400097", "hinglish"),
    ("thakur village kandivali east wala", "Mumbai", "400101", "hinglish"),
    ("jayaprakash nagar brigade millennium ke paas", "Bengaluru", "560078", "hinglish"),
    # --- answerable: Devanagari ---
    ("कोथरूड, पुणे, फ्लैट नंबर 5", "Pune", "411038", "hi"),
    ("बाणेर रोड, पुणे", "Pune", "411045", "hi"),
    ("अंधेरी वेस्ट, मुंबई", "Mumbai", "400053", "hi"),
    ("पवई आईआईटी के पास, मुंबई", "Mumbai", "400076", "hi"),
    ("रोहिणी सेक्टर 3, दिल्ली", "New Delhi", "110085", "hi"),
    ("हौज़ ख़ास, नई दिल्ली", "New Delhi", "110016", "hi"),
    ("कोरमंगला, बेंगलुरु", "Bengaluru", "560034", "hi"),
    ("हिंजवडी फेज़ 1, पुणे", "Pune", "411057", "hi"),
    # --- should NOT be confirmed: no usable locality / not in catalogue ---
    ("near the old banyan tree, plot 9", "Pune", None, "en"),
    ("mere ghar ke paas wali gali", "Mumbai", None, "hinglish"),
    ("flat 4, main road", None, None, "en"),
    ("मेरे घर के पास वाली दुकान", "New Delhi", None, "hi"),
    ("opposite the blue gate, 2nd lane", "Bengaluru", None, "en"),
    ("sector 62 noida", "New Delhi", None, "en"),
    ("connaught place, delhi", "New Delhi", None, "en"),
    ("jayanagar 4th block bangalore", "Bengaluru", None, "en"),
]


def main() -> None:
    rows, per_lang = [], {}
    for raw, city, expect, lang in CASES:
        try:
            m = locality.match_locality(raw, city)
            status, got = m.status, (m.best.pincode if m.best else None)
            conf = m.confidence
        except Exception as e:  # noqa: BLE001
            status, got, conf = f"ERROR:{type(e).__name__}", None, 0.0
        confirmed = status == "MATCHED"
        if expect:
            outcome = "correct" if confirmed and got == expect else ("wrong_confirm" if confirmed else "abstained")
        else:
            outcome = "false_confirm" if confirmed else "correct_abstain"
        rows.append(dict(raw=raw, city=city, lang=lang, expect=expect, status=status, got=got, conf=conf, outcome=outcome))
        per_lang.setdefault(lang, Counter())[outcome] += 1
        mark = "OK " if outcome in ("correct", "correct_abstain") else "-- "
        print(f"{mark}{outcome:15} {status:10} conf={conf!s:6} exp={expect} got={got} | {raw}")

    ans = [r for r in rows if r["expect"]]
    una = [r for r in rows if not r["expect"]]
    n_ok = sum(r["outcome"] == "correct" for r in ans)
    n_wrong = sum(r["outcome"] == "wrong_confirm" for r in ans)
    n_abs = sum(r["outcome"] == "abstained" for r in ans)
    n_fc = sum(r["outcome"] == "false_confirm" for r in una)
    print("\n== summary ==")
    print(f"answerable cases: {len(ans)}  correct: {n_ok} ({n_ok/len(ans):.0%})  wrongly confirmed: {n_wrong}  asked-instead: {n_abs}")
    print(f"unanswerable cases: {len(una)}  correctly not confirmed: {len(una)-n_fc}  falsely confirmed: {n_fc}")
    print(f"confirmed-and-wrong rate across all confirmations: "
          f"{(n_wrong+n_fc)}/{(n_ok+n_wrong+n_fc)}")
    for lang, c in sorted(per_lang.items()):
        print(f"  {lang:9} {dict(c)}")
    os.makedirs("runs", exist_ok=True)
    json.dump({"cases": rows, "summary": dict(answerable=len(ans), correct=n_ok, wrong_confirm=n_wrong,
              asked_instead=n_abs, unanswerable=len(una), false_confirm=n_fc)},
              open("runs/eval_results.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
