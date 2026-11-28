"""
Component B: a Gemini agent that turns the churn score into a retention offer (agentic LLM).

It receives the customer profile and component A's output (probability + top factors),
calls tools to see which offers this customer is eligible for and what each would
cost against the retention budget, then writes the offer and a short message.

Guardrails in code, not in the prompt: the chosen offer must exist in the catalog,
be eligible for this customer and fit the budget; otherwise the case goes to review.

Without GEMINI_API_KEY, or if Gemini fails, a rule-based fallback picks the cheapest
eligible offer that fits, flagged `source: fallback` (the pipeline sends it to review).

Answers are cached in .cache/agent/ (git-ignored) by input and versions, so that the
evaluation and the drift demo don't spend the free quota twice on the same customer.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import env

env.load_env()
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "agent"
MODEL = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.8-flash"
PROMPT_VERSION = "retention-prompt-v1"
MAX_STEPS = 6  # model turns; the last one may not call tools, so it must answer

# Euros per million tokens, paid tier of gemini-3.8-flash (https://ai.google.dev/pricing,
# checked 2026-11-28): $0.75 in / $3.75 out (thinking tokens billed as output) until
# 2026-12-31, then $1.50 / $7.50 from 2027-01-01. Converted at 0.96 EUR/USD (1 EUR = 1.04 USD).
# On the free tier the real cost is 0; we report what it would cost when paid.
PRICE_IN_EUR_PER_M = 0.75 * 0.96
PRICE_OUT_EUR_PER_M = 3.75 * 0.96

# How much we may spend to keep a customer: this share of the revenue we expect to
# lose over the next 12 months (probability x monthly charges x 12). A TEAM DECISION.
BUDGET_SHARE = 0.25
HORIZON_MONTHS = 12

# The offer catalog. `months` x monthly cost = total cost. Tech-support and security
# add-ons are costed at an internal €5/month. Assumed values: adjust in REPORT.md.
CATALOG = [
    {"offer_id": "THANK_YOU", "name": "Personal thank-you note, no discount",
     "description": "A short note thanking the customer for staying with us.",
     "discount_pct": 0, "months": 0, "flat_cost_per_month": 0, "eligible": "everyone"},
    {"offer_id": "DISC10_3M", "name": "10% off for 3 months",
     "description": "10% off the monthly bill for the next 3 months.",
     "discount_pct": 10, "months": 3, "flat_cost_per_month": 0, "eligible": "everyone"},
    {"offer_id": "DISC20_6M", "name": "20% off for 6 months",
     "description": "20% off the monthly bill for the next 6 months.",
     "discount_pct": 20, "months": 6, "flat_cost_per_month": 0, "eligible": "everyone"},
    {"offer_id": "CONTRACT_1Y_15", "name": "15% off when switching to a one-year contract",
     "description": "15% off every month for 12 months if the customer moves from month-to-month to a one-year contract.",
     "discount_pct": 15, "months": 12, "flat_cost_per_month": 0, "eligible": "month-to-month contract"},
    {"offer_id": "TECH_SUPPORT_6M", "name": "Free tech support for 6 months",
     "description": "Tech support add-on free for 6 months.",
     "discount_pct": 0, "months": 6, "flat_cost_per_month": 5, "eligible": "internet service without tech support"},
    {"offer_id": "SECURITY_6M", "name": "Free online security for 6 months",
     "description": "Online security add-on free for 6 months.",
     "discount_pct": 0, "months": 6, "flat_cost_per_month": 5, "eligible": "internet service without online security"},
]
OFFERS = {o["offer_id"]: o for o in CATALOG}


# --- Tools -------------------------------------------------------------------

def _eligible(offer: dict, profile: dict) -> bool:
    rule = offer["eligible"]
    if rule == "month-to-month contract":
        return profile["Contract"] == "Month-to-month"
    if rule == "internet service without tech support":
        return profile["InternetService"] != "No" and profile["TechSupport"] == "No"
    if rule == "internet service without online security":
        return profile["InternetService"] != "No" and profile["OnlineSecurity"] == "No"
    return True


def budget_eur(profile: dict, churn_probability: float) -> float:
    return round(churn_probability * profile["MonthlyCharges"] * HORIZON_MONTHS * BUDGET_SHARE, 2)


def offer_cost_eur(offer_id: str, monthly_charges: float) -> float:
    offer = OFFERS[offer_id]
    per_month = offer["discount_pct"] / 100 * monthly_charges + offer["flat_cost_per_month"]
    return round(per_month * offer["months"], 2)


def lookup_offer_catalog(profile: dict) -> dict:
    """Tool: the offers this customer is eligible for."""
    return {"eligible_offers": [
        {k: o[k] for k in ("offer_id", "name", "description")} for o in CATALOG if _eligible(o, profile)
    ]}


def compute_discount_cost(profile: dict, churn_probability: float, offer_id: str) -> dict:
    """Tool: what an offer costs for this customer, and whether it fits the retention budget."""
    if offer_id not in OFFERS:
        return {"error": f"unknown offer_id {offer_id!r}; use lookup_offer_catalog"}
    cost, budget = offer_cost_eur(offer_id, profile["MonthlyCharges"]), budget_eur(profile, churn_probability)
    return {"offer_id": offer_id, "cost_eur": cost, "budget_eur": budget, "within_budget": cost <= budget,
            "eligible": _eligible(OFFERS[offer_id], profile)}


TOOL_DECLARATIONS = [
    {"name": "lookup_offer_catalog",
     "description": "List the retention offers this customer is eligible for.",
     "parameters_json_schema": {"type": "object", "properties": {}}},
    {"name": "compute_discount_cost",
     "description": "Cost in euros of one offer for this customer, the retention budget, and whether the offer fits it.",
     "parameters_json_schema": {"type": "object", "properties": {
         "offer_id": {"type": "string", "description": "An offer_id from lookup_offer_catalog."}},
         "required": ["offer_id"]}},
]

SYSTEM_PROMPT = """You are a retention assistant for a telecom company. A churn model has scored
one customer. Choose ONE retention offer and write the message the account team will send.

Rules:
- Always call lookup_offer_catalog first, then compute_discount_cost for each offer you consider.
- Only choose an offer that is eligible and within_budget. If no discount fits, choose THANK_YOU.
- Low churn risk (probability below 0.4): prefer THANK_YOU, do not give discounts away.
- Address the main churn factors you are given (e.g. a month-to-month contract -> contract offer,
  no tech support -> tech support offer, high price -> discount).
- The message: 2-4 sentences, polite, in English, addressed to "you" (never invent a name),
  no promises beyond the offer, no mention of churn scores or models.

Reply with JSON only, no code fences:
{"offer_id": "...", "reason": "one sentence for the account team", "message": "the message to the customer"}"""


def _user_prompt(profile: dict, a: dict) -> str:
    return (
        f"Customer profile:\n{json.dumps(profile, indent=1)}\n\n"
        f"Churn probability: {a['churn_probability']} ({a['risk']} risk)\n"
        f"Factors raising the risk: {', '.join(f['factor'] for f in a['top_factors_up']) or 'none'}\n"
        f"Factors lowering the risk: {', '.join(f['factor'] for f in a['top_factors_down']) or 'none'}"
    )


# --- Agent loop --------------------------------------------------------------

def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError(f"no JSON in the answer: {text[:200]!r}")
    return json.loads(match.group(0))


def _call_tool(name: str, args: dict, profile: dict, p: float) -> dict:
    if name == "lookup_offer_catalog":
        return lookup_offer_catalog(profile)
    if name == "compute_discount_cost":
        return compute_discount_cost(profile, p, str(args.get("offer_id", "")))
    return {"error": f"unknown tool {name}"}


def _with_retries(fn, attempts: int = 4):
    for i in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - rate limits and transient errors
            text = str(error)
            if i == attempts - 1 or not any(s in text for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500")):
                raise
            time.sleep(min(60, 8 * 2 ** i))


def _gemini(profile: dict, a: dict) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        # No temperature: Gemini 3 models are tuned for the default and can loop below it.
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in TOOL_DECLARATIONS])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=_user_prompt(profile, a))])]
    p = a["churn_probability"]
    trace, tokens_in, tokens_out, model_version = [], 0, 0, MODEL
    final_config = config.model_copy(update={"tool_config": types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="NONE"))})
    for step in range(MAX_STEPS):
        step_config = final_config if step == MAX_STEPS - 1 else config
        if step == MAX_STEPS - 1:
            # Added to the last tool results (same user turn), not as a separate turn.
            contents[-1].parts.append(types.Part.from_text(
                text="You have all the tool results you need. Reply now with the final JSON only."))
        response = _with_retries(lambda: client.models.generate_content(model=MODEL, contents=contents, config=step_config))
        usage = response.usage_metadata
        tokens_in += (usage.prompt_token_count or 0) if usage else 0
        tokens_out += ((usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)) if usage else 0
        model_version = response.model_version or model_version
        calls = response.function_calls or []
        if not calls:
            answer = _parse_json(response.text)
            break
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            args = dict(call.args or {})
            result = _call_tool(call.name, args, profile, p)
            trace.append({"tool": call.name, "args": args, "result": result})
            parts.append(types.Part.from_function_response(name=call.name, response=result))
        contents.append(types.Content(role="user", parts=parts))
    else:
        raise RuntimeError(f"no final answer after {MAX_STEPS} steps")
    return {
        "offer_id": answer.get("offer_id"), "reason": answer.get("reason", ""), "message": answer.get("message", ""),
        "tool_calls": trace, "source": "gemini", "model_version": model_version,
        "tokens_in": tokens_in, "tokens_out": tokens_out,
    }


def _fallback(profile: dict, a: dict, why: str) -> dict:
    """Rule-based stand-in: the eligible offer that fits the budget and addresses the top factor."""
    p = a["churn_probability"]
    trace = [{"tool": "lookup_offer_catalog", "args": {}, "result": lookup_offer_catalog(profile)}]
    preferred = ["THANK_YOU"]
    if p >= 0.4:
        factors = " ".join(f["factor"] for f in a["top_factors_up"])
        if "Month-to-month" in factors:
            preferred = ["CONTRACT_1Y_15", "DISC10_3M"]
        elif "TechSupport = No" in factors:
            preferred = ["TECH_SUPPORT_6M", "DISC10_3M"]
        elif "OnlineSecurity = No" in factors:
            preferred = ["SECURITY_6M", "DISC10_3M"]
        else:
            preferred = ["DISC20_6M", "DISC10_3M"]
        preferred.append("THANK_YOU")
    chosen = "THANK_YOU"
    for offer_id in preferred:
        check = compute_discount_cost(profile, p, offer_id)
        trace.append({"tool": "compute_discount_cost", "args": {"offer_id": offer_id}, "result": check})
        if check["eligible"] and check["within_budget"]:
            chosen = offer_id
            break
    offer = OFFERS[chosen]
    message = ("Thank you for being with us. " + (f"We'd like to offer you {offer['name'].lower()}: "
               f"{offer['description']}" if chosen != "THANK_YOU" else "We are here if you need anything."))
    return {"offer_id": chosen, "reason": f"rule-based fallback ({why})", "message": message, "tool_calls": trace,
            "source": "fallback", "model_version": "rules-v1", "tokens_in": 0, "tokens_out": 0}


def _cache_key(profile: dict, a: dict) -> str:
    blob = json.dumps([MODEL, PROMPT_VERSION, BUDGET_SHARE, CATALOG, profile, a], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def check_offer(profile: dict, a: dict, offer_id) -> list[str]:
    """The guardrails. Each problem found sends the case to review."""
    if offer_id not in OFFERS:
        return [f"offer {offer_id!r} is not in the catalog"]
    problems = []
    if not _eligible(OFFERS[offer_id], profile):
        problems.append(f"customer is not eligible for {offer_id}")
    cost, budget = offer_cost_eur(offer_id, profile["MonthlyCharges"]), budget_eur(profile, a["churn_probability"])
    if cost > budget:
        problems.append(f"{offer_id} costs €{cost} > budget €{budget}")
    return problems


def run(profile: dict, a: dict) -> dict:
    """Component B. Returns the offer, the message, the tool calls, cost and guardrail results."""
    key = _cache_key(profile, a)
    cache_file = CACHE_DIR / f"{key}.json"
    cached = False
    if cache_file.is_file():
        out, cached = json.loads(cache_file.read_text()), True
    elif not os.environ.get("GEMINI_API_KEY", "").strip():
        out = _fallback(profile, a, "GEMINI_API_KEY not set")
    else:
        try:
            out = _gemini(profile, a)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(out))
        except Exception as error:  # noqa: BLE001 - never crash the app on the LLM
            out = _fallback(profile, a, f"Gemini error: {type(error).__name__}: {str(error)[:150]}")
    offer_id = out["offer_id"]
    cost_full = (out["tokens_in"] * PRICE_IN_EUR_PER_M + out["tokens_out"] * PRICE_OUT_EUR_PER_M) / 1e6
    return out | {
        "offer_name": OFFERS[offer_id]["name"] if offer_id in OFFERS else None,
        "offer_cost_eur": offer_cost_eur(offer_id, profile["MonthlyCharges"]) if offer_id in OFFERS else None,
        "budget_eur": budget_eur(profile, a["churn_probability"]),
        "guardrail_problems": check_offer(profile, a, offer_id),
        "cached": cached,
        # What this request spent now (0 when cached), and what it costs uncached.
        "tokens": 0 if cached else out["tokens_in"] + out["tokens_out"],
        "llm_cost_eur": 0.0 if cached else round(cost_full, 6),
        "llm_cost_eur_uncached": round(cost_full, 6),
    }
