"""
Monitoring: quality signals over time, drift against the reference set, alerts.

Drift thresholds measured by drift_calibration.py (eval/drift_calibration.csv): 1,000
random windows of test-split customers (not in the reference set), with 0-100% of each
window replaced by senior citizens. Share of windows that alert:

  PSI_ALERT  w50 normal  w100 normal  w100 30% seniors  w100 50% seniors  w100 all seniors
  0.25 (old)    33%         9.5%           21%               49%              100%
  0.30          19%         3.0%            9%               27%              99.9%
  0.35          12%         1.6%            4%               12%               99%
  0.40           7%         0.7%          1.5%                7%               98%
  At window 20 every setting gives ~40% false alarms (the noise term dominates).

We chose PSI_ALERT = 0.30 and MIN_WINDOW = 50: 3% false alarms on a full window of 100,
and a window of traffic from a new segment is caught 99.9% of the time. A partial mix
is mostly missed (27% at half seniors); the quality signals over time cover that case.
Below 50 requests the check stays silent instead of alarming on noise.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_ALERT = 0.30       # alert when a feature's PSI exceeds this (see the table above)...
NOISE_MULTIPLE = 2     # ...and this many times the PSI expected by chance (psi_noise)
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 50        # ...and stays silent with fewer than this (at 20, ~40% false alarms)
THUMBS_DOWN_ALERT = 0.4  # alert when more than this share of the last rated requests is 👎...
MIN_RATED = 20           # ...once at least this many are rated
# Why 40% and 20: the LLM judge fails 17% of offers (eval/results.csv). If users dislike
# offers at that normal rate, 20 ratings exceed 40% 👎 with probability 0.3% (binomial),
# so the alert almost never fires on normal traffic; if half of the offers are bad, it
# fires 75% of the time at 20 ratings and 97% at 100.
FALLBACK_ALERT = 0.2     # alert when more than this share of offers is written by the fallback (Gemini down / quota)


def _component_b(logs: pd.DataFrame, key: str) -> pd.Series:
    """One field of component B's output for each logged request (None if absent)."""
    if "outputs" not in logs:
        return pd.Series([None] * len(logs), index=logs.index)
    return logs["outputs"].map(lambda o: ((o or {}).get("component_b") or {}).get(key))


def _bin(values: np.ndarray, reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin index of each value, with bins defined by the reference.

    A feature with few distinct values in the reference (counts, labels coded as
    numbers) gets one bin per value plus one for anything else; a continuous one
    gets quantile bins, so each holds about the same share of the reference.
    """
    distinct = np.unique(reference)
    if len(distinct) <= bins:
        index = np.searchsorted(distinct, values)
        found = (index < len(distinct)) & (distinct[np.minimum(index, len(distinct) - 1)] == values)
        return np.where(found, index, len(distinct))
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, values, side="right")


def psi(reference, current, bins: int = PSI_BINS) -> float:
    """Population stability index of `current` against `reference`.

    0 means the same distribution; the usual rule of thumb is < 0.1 stable,
    0.1-0.25 moderate, > 0.25 a large shift. With small samples, though, PSI is
    large by chance alone: see `psi_noise`.
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    ref_bins, cur_bins = _bin(reference, reference, bins), _bin(current, reference, bins)
    n_bins = max(ref_bins.max(), cur_bins.max()) + 1
    expected = np.bincount(ref_bins, minlength=n_bins) / len(reference)
    actual = np.bincount(cur_bins, minlength=n_bins) / len(current)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_noise(n_reference: int, n_current: int, bins: int = PSI_BINS) -> float:
    """PSI you would expect by chance, with no drift at all, for these sample sizes.

    About (bins - 1) * (1/n_reference + 1/n_current): with 40 reference inputs and
    20 live ones that is already 0.3. An alert below this is a coin toss.
    """
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: alert when PSI exceeds PSI_ALERT *and* NOISE_MULTIPLE times what
    chance alone would give with these sample sizes.
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            value = psi(reference[feature], current[feature])
            noise = psi_noise(reference[feature].notna().sum(), max(current[feature].notna().sum(), 1))
            threshold = max(PSI_ALERT, NOISE_MULTIPLE * noise)
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "alert": bool(value > threshold)})
    return pd.DataFrame(rows, columns=["feature", "psi", "threshold", "alert"])


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality(logs: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot."""
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
    })
    if "f_confidence" in df:
        signals["mean confidence"] = df["f_confidence"].resample(freq).mean()
    if "f_churn_probability" in df:
        signals["mean churn probability"] = df["f_churn_probability"].resample(freq).mean()
    source = _component_b(df, "source")
    scored = source.notna()
    signals["share fallback (no agent)"] = (source[scored] == "fallback").astype(float).resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": [0]})
    rated = logs["feedback"].dropna().astype(float)
    rows = {
        "requests": len(logs),
        "sent to review": f"{logs['review'].mean():.0%}",
        "rated 👍/👎": len(rated),
        "share 👎 (of rated)": f"{(rated < 0).mean():.0%}" if len(rated) else "-",
        "median latency (s)": round(float(logs["latency_s"].median()), 2),
        "mean cost per request (€)": round(float(logs["cost_eur"].mean()), 5),
        "total cost (€)": round(float(logs["cost_eur"].sum()), 4),
    }
    return pd.DataFrame({"metric": list(rows), "value": [str(v) for v in rows.values()]})


def offer_mix(logs: pd.DataFrame) -> pd.DataFrame:
    """How many requests ended in each action / offer."""
    if logs.empty:
        return pd.DataFrame(columns=["action", "requests", "share"])
    status, offer = _component_b(logs, "status"), _component_b(logs, "offer_id")
    action = pd.Series(
        ["refused" if s == "refused" else "review" if r else str(o) for s, r, o in zip(status, logs["review"], offer)],
        index=logs.index)
    counts = action.value_counts()
    return pd.DataFrame({"action": counts.index, "requests": counts.values,
                         "share": [f"{v / len(logs):.0%}" for v in counts.values]})


def alerts(logs: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    """The alert rules. Each fired alert is one message."""
    fired = []
    window = logs.tail(WINDOW)
    if reference is not None and len(window) >= MIN_WINDOW:
        report = drift(reference, live_features(window))
        for row in report[report["alert"]].itertuples():
            fired.append(f"Drift in `{row.feature}`: PSI {row.psi} > {row.threshold} over the last {len(window)} requests.")
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    if len(rated) >= MIN_RATED and (rated < 0).mean() > THUMBS_DOWN_ALERT:
        fired.append(f"{(rated < 0).mean():.0%} of the last {len(rated)} rated requests are 👎 (> {THUMBS_DOWN_ALERT:.0%}).")
    source = _component_b(window, "source").dropna() if not window.empty else pd.Series(dtype=object)
    if len(source) >= 5 and (source == "fallback").mean() > FALLBACK_ALERT:
        fired.append(f"{(source == 'fallback').mean():.0%} of the last {len(source)} offers came from the rule-based "
                     f"fallback (> {FALLBACK_ALERT:.0%}): is Gemini down or out of quota?")
    return fired
