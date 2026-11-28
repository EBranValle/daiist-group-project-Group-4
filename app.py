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
    up = "\n".join(f"- ⬆ {f['factor']} (+{f['effect']})" for f in a["top_factors_up"])
    down = "\n".join(f"- ⬇ {f['factor']} ({f['effect']})" for f in a["top_factors_down"])
    return (f"### Churn probability: {a['churn_probability']:.0%} ({a['risk']} risk)\n"
            f"**Raising the risk**\n{up or '- none'}\n\n**Lowering the risk**\n{down or '- none'}")


def _offer_markdown(b: dict) -> str:
    if b.get("status") == "refused":
        return b["message"]
    tools = " → ".join(t["tool"] + (f"({t['args'].get('offer_id')})" if t["args"] else "") for t in b["tool_calls"])
    return (f"### {b['offer_name']} (`{b['offer_id']}`)\n"
            f"Cost **€{b['offer_cost_eur']}** · budget €{b['budget_eur']} · written by **{b['source']}**\n\n"
            f"> {b['message']}\n\n*Why:* {b['reason']}\n\n<small>Tool calls: {tools}</small>")


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me a customer profile first (fill the form and click 'Use form').")
    record = serve(raw_input)
    outputs = record["outputs"]
    reasons = outputs["component_b"].get("review_reasons", [])
    if outputs["component_b"].get("status") == "refused":
        status = "⛔ **Out of scope: refused.**"
    elif record["review"]:
        status = "⚠️ **Sent to a person for review:** " + "; ".join(reasons) + "."
    else:
        status = "✅ **Handled automatically:** the offer can be sent."
    status += f"  <small>Latency {record['latency_s']} s, LLM cost €{record['cost_eur']:.5f}, {record['tokens']} tokens.</small>"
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

with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. "
                    "Offers are written by the rule-based fallback and sent to review. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Accordion("Customer form", open=True):
                    form = []
                    with gr.Row():
                        for field in FORM_FIELDS:
                            default = pipeline.EXAMPLE[field]
                            if field == "SeniorCitizen":
                                form.append(gr.Radio(["No", "Yes"], value="Yes" if default else "No", label="Senior citizen", min_width=160))
                            elif field == "tenure":
                                form.append(gr.Number(value=default, label="Tenure (months)", precision=0, minimum=0, min_width=160))
                            elif field == "MonthlyCharges":
                                form.append(gr.Number(value=default, label="Monthly charges (€)", minimum=0, min_width=160))
                            else:
                                form.append(gr.Dropdown(churn_model.CATEGORICAL[field], value=default, label=field, min_width=160))
                    use_form = gr.Button("Use form ↓")
            with gr.Column(scale=2):
                example = gr.Dropdown(list(EXAMPLES), label="…or load an example case", value=None)
                raw_input = gr.Textbox(label="Customer profile (JSON)", lines=14, value=json.dumps(pipeline.EXAMPLE, indent=1))
                run_button = gr.Button("Score and draft offer", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            out_a = gr.Markdown(label="Component A: churn model")
            out_b = gr.Markdown(label="Component B: retention agent")
        with gr.Row():
            up = gr.Button("👍 Good offer")
            down = gr.Button("👎 Bad offer")
        with gr.Accordion("Full output (as logged)", open=False):
            details = gr.JSON()
        use_form.click(on_form, form, raw_input, api_name=False)
        example.change(on_example, example, raw_input, api_name=False)
        run_button.click(on_run, raw_input, [out_a, out_b, status, details, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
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
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
