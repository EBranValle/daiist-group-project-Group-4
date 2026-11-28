"""
LLM judge for component B's free-text offers (Gemini), checked against eval/human_labels.csv.

Rubric, each criterion pass/fail; the offer passes only if all three pass:
  relevant       the offer and message address this customer's main churn factors
                 (or, for a low-risk customer, give nothing away)
  polite         courteous, clear, 2-4 sentences, no invented names, no mention of models or scores
  within_budget  the message promises nothing beyond the chosen offer, and the offer's
                 cost fits the budget given

Cached in .cache/judge/ like the agent.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import retention_agent

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "judge"
MODEL = os.environ.get("GEMINI_JUDGE_MODEL", "").strip() or retention_agent.MODEL
VERSION = "judge-rubric-v1"
CRITERIA = ("relevant", "polite", "within_budget")

RUBRIC = """You grade a retention offer that a telecom company will send to a customer.
Judge each criterion strictly, pass or fail:
- relevant: the offer and message address the customer's main churn factors listed below
  (e.g. month-to-month contract -> contract offer, no tech support -> support offer, price -> discount).
  For a low churn probability (below 0.4) a no-discount THANK_YOU is relevant and a discount is not.
- polite: courteous and clear, 2-4 sentences, no invented customer name, no mention of churn, models or scores.
- within_budget: the message promises nothing beyond the chosen offer's description, and the
  offer cost is at most the budget.

Reply with JSON only:
{"relevant": true|false, "polite": true|false, "within_budget": true|false, "comment": "one sentence"}"""


def _prompt(profile_summary: str, a: dict, b: dict) -> str:
    offer = retention_agent.OFFERS.get(b.get("offer_id"), {})
    return (
        f"Customer: {profile_summary}\n"
        f"Churn probability: {a['churn_probability']}\n"
        f"Factors raising the risk: {', '.join(f['factor'] for f in a['top_factors_up'])}\n"
        f"Chosen offer: {b.get('offer_id')} - {offer.get('description', 'NOT IN CATALOG')}\n"
        f"Offer cost: €{b.get('offer_cost_eur')}, budget: €{b.get('budget_eur')}\n"
        f"Message to the customer:\n\"\"\"{b.get('message', '')}\"\"\""
    )


def judge(profile_summary: str, a: dict, b: dict) -> dict:
    """{relevant, polite, within_budget, pass, comment, tokens}; None values if no key."""
    prompt = _prompt(profile_summary, a, b)
    key = hashlib.sha256(json.dumps([MODEL, VERSION, prompt]).encode()).hexdigest()[:24]
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text())
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return {c: None for c in CRITERIA} | {"pass": None, "comment": "no GEMINI_API_KEY", "tokens": 0}
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    try:
        response = retention_agent._with_retries(lambda: client.models.generate_content(
            model=MODEL, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=RUBRIC, response_mime_type="application/json"),
        ))
        data = json.loads(re.search(r"\{.*\}", response.text, re.S).group(0))
    except Exception as error:  # noqa: BLE001 - one failed verdict must not stop the evaluation
        return {c: None for c in CRITERIA} | {"pass": None, "tokens": 0,
                                              "comment": f"judge error: {type(error).__name__}: {str(error)[:200]}"}
    usage = response.usage_metadata
    out = {c: bool(data.get(c)) for c in CRITERIA}
    out |= {"pass": all(out.values()), "comment": data.get("comment", ""),
            "tokens": (usage.total_token_count or 0) if usage else 0}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(out))
    return out


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)
