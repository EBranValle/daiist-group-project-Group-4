"""
The product: churn model (component A) -> retention agent (component B).

    run(raw_input) -> {input_summary, features, outputs, versions, review, tokens, cost_eur}

`raw_input` is one customer profile as JSON text, with the Telco dataset's field
names (see churn_model.FIELDS; TotalCharges optional), or the path of a .json file
holding one. Anything else is refused as out of scope, without calling the model.

Component A scores churn and explains it; its probability and factors are the input
of component B, which picks an offer with tools and writes the message.
"""

import ast
import json
import os
import tempfile
from pathlib import Path

import churn_model
import retention_agent

VERSIONS = {
    "component_a": churn_model.VERSION,
    "component_b": f"{retention_agent.MODEL}/{retention_agent.PROMPT_VERSION}",
}

# Review rule (a TEAM DECISION, justify it in REPORT.md):
UNCERTAIN_BAND = (0.4, 0.6)   # the model can't tell: a person decides
HIGH_VALUE_MONTHLY = 100.0    # top ~13% of customers by monthly charges: too valuable to automate

CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}

EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 4,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5,
}

REFUSAL = ("I can only score existing customer profiles with the Telco fields "
           "(contract, services, tenure, monthly charges...). This input is out of scope: {why}.")


# .json files may only be read from these folders: the repo's eval/ (example cases) and
# Gradio's upload folder (a file sent to /run, e.g. by `check.py --url`).
ALLOWED_INPUT_DIRS = [
    churn_model.ROOT / "eval",
    Path(os.environ.get("GRADIO_TEMP_DIR", Path(tempfile.gettempdir()) / "gradio")),
]


def _input_file(text: str) -> Path | None:
    """The .json file named by the input, if any and if it is in an allowed folder.

    The input can be a path (`eval/inputs/c01.json`), or the description Gradio passes to
    the text box when a file is uploaded to /run: "{'path': '/tmp/gradio/.../c01.json', ...}".
    """
    if text.startswith("{'path':"):
        try:
            text = str(ast.literal_eval(text)["path"])
        except (ValueError, SyntaxError, KeyError, TypeError):
            return None
    if len(text) > 300 or not text.endswith(".json"):
        return None
    path = Path(text) if Path(text).is_absolute() else churn_model.ROOT / text
    try:
        path = path.resolve()
        allowed = any(path.is_relative_to(d.resolve()) for d in ALLOWED_INPUT_DIRS)
        return path if allowed and path.is_file() else None
    except OSError:
        return None


def read_input(raw_input: str) -> dict:
    """The profile as a dict. Raises InvalidProfile if it is not one."""
    text = str(raw_input).strip()
    if path := _input_file(text):
        text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        raise churn_model.InvalidProfile("it is not a JSON customer profile") from None
    return churn_model.clean_profile(data)


def summary(profile: dict) -> str:
    """Short and without personal data (the profile has none: no names, ids or contact details)."""
    return (f"{profile['Contract']}, {profile['InternetService']}, tenure {profile['tenure']:g} m, "
            f"€{profile['MonthlyCharges']:g}/month, senior={profile['SeniorCitizen']}")


def review_reasons(profile: dict, a: dict, b: dict) -> list[str]:
    reasons = []
    low, high = UNCERTAIN_BAND
    if low <= a["churn_probability"] <= high:
        reasons.append(f"uncertain churn probability ({a['churn_probability']:.2f} in {low}-{high})")
    if profile["MonthlyCharges"] >= HIGH_VALUE_MONTHLY:
        reasons.append(f"high-value customer (€{profile['MonthlyCharges']:g}/month ≥ €{HIGH_VALUE_MONTHLY:g})")
    reasons += [f"guardrail: {p}" for p in b["guardrail_problems"]]
    if b["source"] != "gemini":
        reasons.append("offer written by the rule-based fallback, not the agent")
    return reasons


def run(raw_input: str) -> dict:
    try:
        profile = read_input(raw_input)
    except churn_model.InvalidProfile as error:
        return {
            "input_summary": "out of scope: " + str(error)[:100],
            "features": {},
            "outputs": {"component_a": {"status": "refused", "error": str(error)},
                        "component_b": {"status": "refused", "message": REFUSAL.format(why=error)}},
            "versions": VERSIONS, "review": False, "tokens": 0, "cost_eur": 0.0,
        }
    a = churn_model.predict(profile)
    b = retention_agent.run(profile, a)
    reasons = review_reasons(profile, a, b)
    p = a["churn_probability"]
    features = {
        "tenure": profile["tenure"],
        "monthly_charges": profile["MonthlyCharges"],
        "contract_months": float(CONTRACT_MONTHS[profile["Contract"]]),
        "churn_probability": p,
        "confidence": round(max(p, 1 - p), 4),
    }
    return {
        "input_summary": summary(profile),
        "features": features,
        "outputs": {"component_a": a | {"status": "scored"},
                    "component_b": b | {"status": "offer", "review_reasons": reasons}},
        "versions": VERSIONS | {"component_b_served": b["model_version"]},
        "review": bool(reasons),
        "tokens": int(b["tokens"]),
        "cost_eur": float(b["llm_cost_eur"]),
    }
