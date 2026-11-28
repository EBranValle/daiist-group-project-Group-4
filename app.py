"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

The App tab's input is one customer profile as JSON (the `/run` endpoint takes the
same text, as do eval/cases.csv and check.py). The form only helps to write it.
"""

import csv
import json
import os
import time

import gradio as gr

import churn_model
import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Churn Rescue"
DESCRIPTION = ("For a telecom's retention team: scores how likely a customer is to leave, explains why, "
               "and drafts a retention offer that fits the budget, or sends the case to a person.")


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

def _examples() -> dict[str, str]:
    path = churn_model.ROOT / "eval" / "cases.csv"
    out = {"Example: new fiber customer, month-to-month": json.dumps(pipeline.EXAMPLE)}
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[f"{r['id']} ({r['kind']}): {r['notes'][:60]}"] = r["input"]
    return out


EXAMPLES = _examples()


def _score_markdown(a: dict) -> str:
    if a.get("status") == "refused":
        return f"**Not scored.** {a['error']}"
    up = "\n".join(f"- ⬆ {f['factor']} <small>(+{f['effect']})</small>" for f in a["top_factors_up"])
    down = "\n".join(f"- ⬇ {f['factor']} <small>({f['effect']})</small>" for f in a["top_factors_down"])
    p = a["churn_probability"]
    filled = round(p * 20)
    bar = "█" * filled + "░" * (20 - filled)
    return (f"## {p:.0%} <small>churn probability · **{a['risk']} risk**</small>\n"
            f"<code class='risk-bar risk-{a['risk']}'>{bar}</code>\n\n"
            f"**Pushing the risk up**\n{up or '- none'}\n\n**Holding the risk down**\n{down or '- none'}")


def _offer_markdown(b: dict) -> str:
    if b.get("status") == "refused":
        return b["message"]
    tools = " → ".join(t["tool"] + (f"({t['args'].get('offer_id')})" if t["args"] else "") for t in b["tool_calls"])
    return (f"## {b['offer_name']}\n"
            f"<small>`{b['offer_id']}` · cost **€{b['offer_cost_eur']}** of a €{b['budget_eur']} budget · "
            f"written by **{b['source']}**</small>\n\n"
            f"> {b['message']}\n\n**Why this offer:** {b['reason']}\n\n<small>Tool calls: {tools}</small>")


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me a customer profile first: fill in the form or load an example case.")
    record = serve(raw_input)
    outputs = record["outputs"]
    reasons = outputs["component_b"].get("review_reasons", [])
    if outputs["component_b"].get("status") == "refused":
        status = "<div class='banner refused'>⛔ <b>Out of scope: refused.</b>"
    elif record["review"]:
        status = "<div class='banner review'>⚠️ <b>Sent to a person for review:</b> " + "; ".join(reasons) + "."
    else:
        status = "<div class='banner ok'>✅ <b>Handled automatically:</b> the offer can be sent."
    status += (f"<br><small>Latency {record['latency_s']} s · LLM cost €{record['cost_eur']:.5f} · "
               f"{record['tokens']} tokens</small></div>")
    return _score_markdown(outputs["component_a"]), _offer_markdown(outputs["component_b"]), status, outputs, record["id"]


def on_form(*values):
    profile = dict(zip(FORM_FIELDS, values))
    profile["SeniorCitizen"] = 1 if profile["SeniorCitizen"] == "Yes" else 0
    profile["tenure"] = int(profile["tenure"] or 0)
    return json.dumps(profile, indent=1)


def on_example(name):
    return EXAMPLES.get(name, "")


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    if reference is None:
        alert_text = "No reference set yet: run `uv run python main.py reference` and commit `monitoring/`."
    elif fired:
        alert_text = "### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ✅ No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, monitor.offer_mix(logs)


FORM_FIELDS = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
               "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges"]

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents",
    "tenure": "Tenure (months)", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method", "MonthlyCharges": "Monthly charges (€)",
}
FORM_SECTIONS = [
    ("Customer", ["gender", "SeniorCitizen", "Partner", "Dependents"]),
    ("Contract and billing", ["tenure", "Contract", "MonthlyCharges", "PaperlessBilling", "PaymentMethod"]),
    ("Services", ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]),
]

THEME = gr.themes.Soft(
    primary_hue="indigo", secondary_hue="slate", neutral_hue="slate",
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
)
CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto; }
.section-title { margin: 4px 0 -4px; font-size: 0.8rem; letter-spacing: .06em; text-transform: uppercase; opacity: .7; }
.panel { border: 1px solid var(--border-color-primary) !important; border-radius: 12px !important; padding: 16px 18px !important; background: var(--block-background-fill) !important; box-shadow: var(--block-shadow); }
.panel-title { font-size: 0.8rem; letter-spacing: .06em; text-transform: uppercase; opacity: .65; margin-bottom: 4px; }
.banner { padding: 12px 16px; border-radius: 10px; border: 1px solid transparent; }
.banner.ok { background: rgba(22,163,74,.10); border-color: rgba(22,163,74,.35); }
.banner.review { background: rgba(217,119,6,.12); border-color: rgba(217,119,6,.40); }
.banner.refused { background: rgba(220,38,38,.10); border-color: rgba(220,38,38,.35); }
.risk-bar { font-size: 1.1rem; letter-spacing: -1px; background: none !important; padding: 0 !important; }
.risk-low { color: #16a34a; } .risk-medium { color: #d97706; } .risk-high { color: #dc2626; }
"""

with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# 📡 {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. "
                    "Offers are written by the rule-based fallback and sent to review. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                inputs = {}
                for section, fields in FORM_SECTIONS:
                    gr.Markdown(section, elem_classes="section-title")
                    with gr.Group():
                        with gr.Row():
                            for field in fields:
                                default = pipeline.EXAMPLE[field]
                                if field == "SeniorCitizen":
                                    inputs[field] = gr.Radio(["No", "Yes"], value="Yes" if default else "No", label=LABELS[field], min_width=170)
                                elif field == "tenure":
                                    inputs[field] = gr.Number(value=default, label=LABELS[field], precision=0, minimum=0, min_width=150)
                                elif field == "MonthlyCharges":
                                    inputs[field] = gr.Number(value=default, label=LABELS[field], minimum=0, min_width=150)
                                else:
                                    inputs[field] = gr.Dropdown(churn_model.CATEGORICAL[field], value=default, label=LABELS[field], min_width=150)
                form = [inputs[f] for f in FORM_FIELDS]
            with gr.Column(scale=2):
                example = gr.Dropdown(list(EXAMPLES), label="…or load an example case", value=None)
                with gr.Accordion("Customer profile (JSON)", open=False):
                    raw_input = gr.Textbox(show_label=False, lines=12, value=json.dumps(pipeline.EXAMPLE, indent=1))
                    gr.Markdown("<small>The form fills this in. You can also paste a profile here.</small>")
                run_button = gr.Button("Score and draft offer", variant="primary", size="lg")
        status = gr.HTML()
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="panel"):
                gr.Markdown("1 · Churn risk", elem_classes="panel-title")
                out_a = gr.Markdown("<small>Run a customer to see the churn score and what drives it.</small>")
            with gr.Column(elem_classes="panel"):
                gr.Markdown("2 · Retention offer", elem_classes="panel-title")
                out_b = gr.Markdown("<small>The drafted offer and message appear here.</small>")
                with gr.Row():
                    up = gr.Button("👍 Good offer", size="sm")
                    down = gr.Button("👎 Bad offer", size="sm")
        with gr.Accordion("Full output (as logged)", open=False):
            details = gr.JSON()
        for component in form:
            component.change(on_form, form, raw_input, api_name=False, show_progress="hidden")
        example.change(on_example, example, raw_input, api_name=False)
        run_button.click(on_run, raw_input, [out_a, out_b, status, details, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh", variant="secondary")
        alert_box = gr.Markdown()
        with gr.Row():
            summary_table = gr.Dataframe(label="Summary", interactive=False)
            mix_table = gr.Dataframe(label="Offers and actions", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, mix_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), theme=THEME, css=CSS)
