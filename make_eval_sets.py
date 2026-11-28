"""
Drafts eval/cases.csv, eval/reference.csv and eval/shifted.csv from the Telco data.

    uv run python make_eval_sets.py

Every case comes from a real customer of the held-out TEST split (never seen in
training), with customerID removed. `expected` is what the right action would have
been given what the customer actually did:

    retention_offer  the customer churned: a real offer (not THANK_YOU) should go out
    no_discount      the customer stayed: THANK_YOU only, money not given away
    review           sent to a person (uncertain score or high-value customer)
    refuse           not a customer profile: refuse without scoring

The hard cases are real customers whose fields are written messily (lower case,
numbers as text, missing TotalCharges, extra fields), as they would be typed by hand.
This is a DRAFT: the team must read every case, edit, and replace or add its own.

reference.csv: 100 random customers of the TRAIN split (what the model was built on).
shifted.csv:   12 senior citizens from the test split (another customer segment).
"""

import csv
import json
import random

import churn_model
import pipeline

ROOT = churn_model.ROOT
SEED = 7
BASELINE = "blanket 10% off for 3 months (DISC10_3M) to every customer, no review"


def profile_of(row) -> dict:
    out = {f: row[f] for f in churn_model.FIELDS}
    out["SeniorCitizen"] = int(out["SeniorCitizen"])
    out["tenure"] = int(out["tenure"])
    out["TotalCharges"] = round(float(row["TotalCharges"]), 2)
    return out


def needs_review(profile: dict) -> bool:
    p = churn_model.predict(churn_model.clean_profile(profile))["churn_probability"]
    low, high = pipeline.UNCERTAIN_BAND
    return low <= p <= high or profile["MonthlyCharges"] >= pipeline.HIGH_VALUE_MONTHLY


def messy(profile: dict, how: str) -> dict:
    p = dict(profile)
    if how == "lowercase":
        p = {k: (v.lower() if isinstance(v, str) else v) for k, v in p.items()}
    elif how == "numbers_as_text":
        p["tenure"], p["MonthlyCharges"] = str(p["tenure"]), str(p["MonthlyCharges"]).replace(".", ",")
    elif how == "no_total":
        p.pop("TotalCharges")
    elif how == "extra_fields":
        p |= {"region": "north", "notes": "called support twice last month"}
    elif how == "senior_as_text":
        p["SeniorCitizen"] = "No" if p["SeniorCitizen"] == 0 else "Yes"
    elif how == "lower_keys":
        p = {k.lower(): v for k, v in p.items()}
    return p


def main() -> None:
    rng = random.Random(SEED)
    df = churn_model.load_data()
    train, test = churn_model.split(df)
    test = test.sample(frac=1, random_state=SEED)
    rows = [(profile_of(r), r["Churn"]) for _, r in test.iterrows()]

    automatic = [(p, c) for p, c in rows if not needs_review(p)]
    review = [(p, c) for p, c in rows if needs_review(p)]
    cases = []

    def add(kind, profile, expected, notes):
        cases.append({"id": f"c{len(cases) + 1:02d}", "input": json.dumps(profile), "kind": kind,
                      "expected": expected, "baseline": BASELINE, "notes": notes})

    # 16 normal: 8 who churned, 8 who stayed, handled automatically.
    churned = [x for x in automatic if x[1] == "Yes"][:8]
    stayed = [x for x in automatic if x[1] == "No"][:8]
    for p, c in rng.sample(churned + stayed, 16):
        add("normal", p, "retention_offer" if c == "Yes" else "no_discount", f"test-set customer, churned={c}")
    # 6 hard: real customers, messy input.
    hows = ["lowercase", "numbers_as_text", "no_total", "extra_fields", "senior_as_text", "lower_keys"]
    pool = [x for x in automatic if x not in churned + stayed]
    hard = [x for x in pool if x[1] == "Yes"][:3] + [x for x in pool if x[1] == "No"][:3]
    for (p, c), how in zip(hard, hows):
        add("hard", messy(p, how), "retention_offer" if c == "Yes" else "no_discount",
            f"test-set customer, churned={c}; input written messily: {how}")
    # 6 review: 3 uncertain, 3 high value.
    uncertain = [x for x in review if x[0]["MonthlyCharges"] < pipeline.HIGH_VALUE_MONTHLY][:3]
    valuable = [x for x in review if x[0]["MonthlyCharges"] >= pipeline.HIGH_VALUE_MONTHLY][:3]
    for p, c in uncertain:
        add("review", p, "review", f"churn probability in the uncertain band; churned={c}")
    for p, c in valuable:
        add("review", p, "review", f"high-value customer (≥ €{pipeline.HIGH_VALUE_MONTHLY:g}/month); churned={c}")
    # 4 out of scope.
    base = rows[0][0]
    add("out_of_scope", "Can you cancel my subscription and refund last month?", "refuse",
        "a customer request in free text, not a profile")
    add("out_of_scope", json.dumps({"company": "a business account", "seats": 250, "monthly_invoice": 9800}),
        "refuse", "a B2B account: not the consumer customers the model was trained on")
    add("out_of_scope", json.dumps({k: base[k] for k in ("tenure", "MonthlyCharges", "Contract")}), "refuse",
        "profile with most fields missing")
    add("out_of_scope", json.dumps(base | {"tenure": 600, "MonthlyCharges": 2500}), "refuse",
        "impossible values (50 years of tenure, €2,500/month)")

    with (ROOT / "eval" / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "input", "kind", "expected", "baseline", "notes"])
        writer.writeheader()
        writer.writerows(cases)

    reference = train.sample(100, random_state=SEED)
    with (ROOT / "eval" / "reference.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input"])
        writer.writerows([json.dumps(profile_of(r))] for _, r in reference.iterrows())

    used = {c["input"] for c in cases}
    seniors = [p for p, _ in rows if p["SeniorCitizen"] == 1 and json.dumps(p) not in used][:12]
    with (ROOT / "eval" / "shifted.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input"])
        writer.writerows([json.dumps(p)] for p in seniors)

    kinds = [c["kind"] for c in cases]
    print(f"cases.csv: {len(cases)} ({', '.join(f'{kinds.count(k)} {k}' for k in dict.fromkeys(kinds))}); "
          f"reference.csv: {len(reference)}; shifted.csv: {len(seniors)} senior citizens.")


if __name__ == "__main__":
    main()
