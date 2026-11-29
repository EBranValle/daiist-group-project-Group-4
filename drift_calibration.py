"""
How often the drift alert fires on normal traffic (false alarms) and on shifted traffic.

    uv run python drift_calibration.py      # writes eval/drift_calibration.csv

Normal windows: random customers of the test split (none of them is in the reference
set, which comes from the train split). Shifted windows: the same, with a share of the
window replaced by senior citizens, the segment of the drift demo. Each window goes
through monitor.drift() exactly as the Monitoring tab does. Only component A runs,
so it is fast and costs nothing.
"""

import numpy as np
import pandas as pd

import churn_model
import monitor
import pipeline

WINDOWS = 1000
THRESHOLDS = (0.25, 0.30, 0.35, 0.40)
SIZES = (50, 100)
SHIFTS = (0.0, 0.3, 0.5, 1.0)
SEED = 0


def features(df: pd.DataFrame) -> pd.DataFrame:
    """The drift features of pipeline.run(), computed in bulk."""
    p = churn_model._model().predict_proba(df[churn_model.FIELDS])[:, 1]
    return pd.DataFrame({
        "tenure": df["tenure"].to_numpy(),
        "monthly_charges": df["MonthlyCharges"].to_numpy(),
        "contract_months": df["Contract"].map(pipeline.CONTRACT_MONTHS).astype(float).to_numpy(),
        "churn_probability": p.round(4),
        "confidence": np.maximum(p, 1 - p).round(4),
    })


def main() -> None:
    reference = monitor.load_reference()
    _, test = churn_model.split(churn_model.load_data())
    everyone = features(test)
    seniors = everyone[(test["SeniorCitizen"] == "1").to_numpy()]
    rng = np.random.default_rng(SEED)
    rows = []
    for size in SIZES:
        for shift in SHIFTS:
            windows = []
            for _ in range(WINDOWS):
                k = int(round(size * shift))
                windows.append(pd.concat([
                    seniors.iloc[rng.choice(len(seniors), k, replace=False)],
                    everyone.iloc[rng.choice(len(everyone), size - k, replace=False)],
                ]))
            for threshold in THRESHOLDS:
                monitor.PSI_ALERT = threshold
                fired = np.mean([monitor.drift(reference, w)["alert"].any() for w in windows])
                rows.append({"window": size, "share_seniors": shift, "psi_alert": threshold, "alert_rate": round(fired, 3)})
            print(f"  window {size}, {shift:.0%} seniors done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(churn_model.ROOT / "eval" / "drift_calibration.csv", index=False)
    wide = table.pivot_table(index="psi_alert", columns=["window", "share_seniors"], values="alert_rate")
    print("\nShare of windows that alert (share_seniors 0 = false alarms):\n")
    print(wide.to_string())


if __name__ == "__main__":
    main()
