"""
Evaluation. `uv run python main.py evaluate`

1. Component A on the 1,409-customer held-out test split (eval/component_a_metrics.csv,
   written by churn_model.py), plus calibration of its probabilities.
2. Component B on the cases it receives: tool use, guardrails, fallback rate.
3. End to end on eval/cases.csv, against the baseline (blanket 10% off to everyone).
4. The LLM judge on every offer, and its agreement with eval/human_labels.csv.
5. Value in euros on the whole test split: product vs. baseline vs. doing nothing.
6. Cost and latency per request.

Outputs (commit them, REPORT.md quotes them): eval/results.csv, eval/judge_results.csv,
eval/offers_to_label.csv (for your own labels), eval/value.csv, eval/calibration.csv.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import churn_model
import env
import judge
import pipeline
import retention_agent

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"
HUMAN_LABELS = EVAL / "human_labels.csv"

# --- Business assumptions (TEAM DECISIONS: justify them in REPORT.md) ---------------
# Share of customers who would have churned and stay because of the offer they get.
SAVE_RATE = {"THANK_YOU": 0.00, "DISC10_3M": 0.15, "DISC20_6M": 0.30, "CONTRACT_1Y_15": 0.35,
             "TECH_SUPPORT_6M": 0.20, "SECURITY_6M": 0.20}
REVIEW_COST_EUR = 4.0        # ~6 minutes of an account manager per reviewed case
VALUE_HORIZON_MONTHS = 12    # revenue kept for a saved customer
BASELINE_OFFER = "DISC10_3M"


def action(result: dict) -> str:
    """What the product did: refuse, review, retention_offer or no_discount."""
    b = result["outputs"]["component_b"]
    if b.get("status") == "refused":
        return "refuse"
    if result["review"]:
        return "review"
    return "no_discount" if b["offer_id"] == "THANK_YOU" else "retention_offer"


def is_correct(case: dict, result: dict) -> bool:
    return action(result) == case["expected"].strip()


def baseline_correct(case: dict) -> bool | None:
    """The baseline sends DISC10_3M to every customer and never reviews."""
    expected = case["expected"].strip()
    if expected == "refuse":
        return None  # not a customer: the baseline never sees it
    return expected == "retention_offer"


# --- 1. Component A ------------------------------------------------------------

def component_a() -> None:
    print("\n## 1. Component A: churn model, held-out test split\n")
    print(pd.read_csv(EVAL / "component_a_metrics.csv").to_string(index=False))
    df = churn_model.load_data()
    _, test = churn_model.split(df)
    p = churn_model._model().predict_proba(test[churn_model.FIELDS])[:, 1]
    bins = pd.cut(p, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    calib = pd.DataFrame({"bin": bins, "p": p, "churned": test["churn"].to_numpy()}).groupby("bin", observed=True).agg(
        customers=("p", "size"), mean_predicted=("p", "mean"), share_churned=("churned", "mean")).round(3)
    calib.to_csv(EVAL / "calibration.csv")
    print("\nCalibration (are probabilities honest?):\n" + calib.to_string())
    low, high = pipeline.UNCERTAIN_BAND
    in_band = ((p >= low) & (p <= high)).mean()
    valuable = (test["MonthlyCharges"] >= pipeline.HIGH_VALUE_MONTHLY).mean()
    either = (((p >= low) & (p <= high)) | (test["MonthlyCharges"] >= pipeline.HIGH_VALUE_MONTHLY).to_numpy()).mean()
    print(f"\nReview rule on the test split: {in_band:.1%} uncertain, {valuable:.1%} high value, {either:.1%} either.")


# --- 5. Value in euros -------------------------------------------------------------

def value() -> None:
    """Euros over the test split under three policies. Offers to customers who would have
    stayed cost money and save nothing; offers to churners save SAVE_RATE of them."""
    print("\n## 5. Value on the test split (1,409 customers), euros over 12 months\n")
    df = churn_model.load_data()
    _, test = churn_model.split(df)
    rows = []
    for policy in ("nobody gets an offer", "baseline: 10% off for 3 months to everyone", "product"):
        saved = offers_cost = reviews = 0.0
        for _, r in test.iterrows():
            profile = churn_model.clean_profile(r[churn_model.INPUT_FIELDS].to_dict())
            m, churned = profile["MonthlyCharges"], r["churn"] == 1
            if policy.startswith("nobody"):
                continue
            if policy.startswith("baseline"):
                offer = BASELINE_OFFER
            else:
                a = churn_model.predict(profile)
                # The offer the rules would pick (the agent's choice is evaluated on cases.csv;
                # calling Gemini on 1,409 customers would exceed the free quota).
                offer = retention_agent._fallback(profile, a, "value simulation")["offer_id"]
                if pipeline.review_reasons(profile, a, {"guardrail_problems": [], "source": "gemini"}):
                    reviews += 1
            cost = retention_agent.offer_cost_eur(offer, m)
            if churned:
                kept = SAVE_RATE[offer]
                saved += kept * m * VALUE_HORIZON_MONTHS
                offers_cost += kept * cost  # those who leave anyway never use the discount
            else:
                offers_cost += cost
        rows.append({"policy": policy, "revenue_kept_eur": round(saved), "offer_cost_eur": round(offers_cost),
                     "review_cost_eur": round(reviews * REVIEW_COST_EUR),
                     "net_value_eur": round(saved - offers_cost - reviews * REVIEW_COST_EUR)})
    table = pd.DataFrame(rows)
    table.to_csv(EVAL / "value.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nAssumptions: save rates {SAVE_RATE}, review €{REVIEW_COST_EUR}/case, "
          f"{VALUE_HORIZON_MONTHS}-month horizon. Monthly charges read as euros.")


# --- 2, 3, 4, 6. Cases ---------------------------------------------------------

def run_cases() -> pd.DataFrame:
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        latency = round(time.perf_counter() - started, 3)
        b = result["outputs"]["component_b"]
        verdict = {}
        if b.get("status") == "offer":
            verdict = judge.judge(result["input_summary"], result["outputs"]["component_a"], b)
        rows.append({
            "id": case["id"], "kind": case["kind"].strip().lower(), "expected": case["expected"].strip(),
            "action": action(result), "correct": is_correct(case, result), "baseline_correct": baseline_correct(case),
            "review": result["review"], "review_reasons": "; ".join(b.get("review_reasons", [])),
            "churn_probability": result["outputs"]["component_a"].get("churn_probability"),
            "offer_id": b.get("offer_id"), "offer_cost_eur": b.get("offer_cost_eur"), "budget_eur": b.get("budget_eur"),
            "source": b.get("source"), "n_tool_calls": len(b.get("tool_calls", [])),
            "tools_used": ",".join(sorted({t["tool"] for t in b.get("tool_calls", [])})),
            "guardrail_ok": not b.get("guardrail_problems"), "cached": b.get("cached"),
            "judge_pass": verdict.get("pass"), **{f"judge_{c}": verdict.get(c) for c in judge.CRITERIA},
            "judge_comment": verdict.get("comment"), "judge_tokens": verdict.get("tokens", 0),
            "latency_s": latency, "tokens_uncached": b.get("tokens_in", 0) + b.get("tokens_out", 0),
            "cost_eur_uncached": b.get("llm_cost_eur_uncached", 0.0),
            "message": b.get("message"), "outputs": json.dumps(result["outputs"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    env.load_env()
    component_a()
    results = run_cases()
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).")

    offers = results[results["action"] != "refuse"]
    print("\n## 2. Component B: the agent\n")
    print(f"offers written: {len(offers)}; by Gemini: {(offers['source'] == 'gemini').mean():.0%}, "
          f"fallback: {(offers['source'] == 'fallback').mean():.0%}")
    print(f"called both tools: {offers['tools_used'].eq('compute_discount_cost,lookup_offer_catalog').mean():.0%}; "
          f"mean tool calls: {offers['n_tool_calls'].mean():.1f}; guardrails passed: {offers['guardrail_ok'].mean():.0%}")
    fallback = offers[offers["source"] == "fallback"]
    if len(fallback):
        reasons = fallback["outputs"].map(lambda o: json.loads(o)["component_b"]["reason"]).value_counts()
        print("WHY THE FALLBACK WAS USED (fix this before trusting the numbers):")
        for reason, n in reasons.items():
            print(f"  {n} x {reason}")
    print("offers chosen: " + ", ".join(f"{k} {v}" for k, v in offers["offer_id"].value_counts().items()))

    print("\n## 3. End to end vs. baseline\n")
    by_kind = results.groupby("kind").agg(cases=("id", "count"), product_correct=("correct", "mean"),
                                          baseline_correct=("baseline_correct", lambda s: s.dropna().astype(float).mean()),
                                          sent_to_review=("review", "mean"))
    print(by_kind.round(2).to_string())
    customers = results[results["expected"] != "refuse"]
    print(f"\nAll customer cases: product {customers['correct'].mean():.0%} correct, "
          f"baseline {customers['baseline_correct'].astype(float).mean():.0%}.")
    wrong = results[~results["correct"]]
    if len(wrong):
        print("Wrong: " + ", ".join(f"{r.id} (expected {r.expected}, got {r.action})" for r in wrong.itertuples()))

    print("\n## 4. LLM judge\n")
    judged = results.dropna(subset=["judge_pass"])
    errors = results["judge_comment"].dropna().astype(str)
    errors = errors[errors.str.startswith("judge error")]
    if len(errors):
        print(f"{len(errors)} judge calls failed, e.g.: {errors.iloc[0]}")
    if judged.empty:
        print("Not run: set GEMINI_API_KEY (or see the judge errors above).")
    else:
        judged[["id", "judge_pass", *[f"judge_{c}" for c in judge.CRITERIA], "judge_comment"]].to_csv(
            EVAL / "judge_results.csv", index=False)
        print(f"judge pass rate: {judged['judge_pass'].astype(bool).mean():.0%} of {len(judged)} offers; "
              + ", ".join(f"{c} {judged[f'judge_{c}'].astype(bool).mean():.0%}" for c in judge.CRITERIA))
    offers[["id", "churn_probability", "offer_id", "offer_cost_eur", "budget_eur", "message"]].to_csv(
        EVAL / "offers_to_label.csv", index=False)
    labels = pd.read_csv(HUMAN_LABELS) if HUMAN_LABELS.is_file() else pd.DataFrame(columns=["id", "label"])
    both = judged.merge(labels.dropna(subset=["label"]), on="id")
    if len(both):
        human = both["label"].astype(str).str.strip().str.lower().eq("pass").tolist()
        machine = both["judge_pass"].astype(bool).tolist()
        agree = np.mean([h == m for h, m in zip(human, machine)])
        print(f"agreement with our {len(both)} labels: {agree:.0%}, Cohen's kappa {judge.cohen_kappa(human, machine):.2f}")
    else:
        print("No human labels yet: label eval/offers_to_label.csv into eval/human_labels.csv (id,label,comment; "
              "label = pass or fail) and rerun.")

    value()

    print("\n## 6. Cost and latency per request (cases with an offer)\n")
    print(f"median latency {offers['latency_s'].median():.2f} s (cached answers are faster: "
          f"{offers['cached'].mean():.0%} cached in this run)")
    print(f"agent tokens: mean {offers['tokens_uncached'].mean():.0f}; cost €{offers['cost_eur_uncached'].mean():.5f}/request "
          f"at paid Gemini prices; judge tokens (evaluation only): mean {offers['judge_tokens'].fillna(0).mean():.0f}")


if __name__ == "__main__":
    main()
