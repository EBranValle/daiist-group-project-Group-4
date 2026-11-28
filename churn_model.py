"""
Component A: churn probability and the factors driving it (tabular ML).

    uv run python churn_model.py      # train, compare models, save models/churn_model.joblib

Data: Telco Customer Churn (IBM sample data, also on Kaggle as blastchar/telco-customer-churn),
7,043 customers, no names. `customerID` is dropped and never used.

The model is a logistic regression on one-hot categories and scaled numbers. It is
compared with gradient boosting on the same held-out split (eval/component_a_metrics.csv);
we keep logistic regression because its per-customer explanation is exact
(coefficient x standardised value), not an approximation.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "telco_churn.csv"
MODEL_FILE = ROOT / "models" / "churn_model.joblib"
METRICS_FILE = ROOT / "eval" / "component_a_metrics.csv"
SPLIT_FILE = ROOT / "data" / "split.json"   # which customerIDs are train / test
VERSION = "logreg-v1"
SEED = 42

# TotalCharges is accepted in the input but not used: it is about tenure x MonthlyCharges,
# and that collinearity made the per-customer explanations flip sign.
NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}
FIELDS = NUMERIC + list(CATEGORICAL)
INPUT_FIELDS = FIELDS + ["TotalCharges"]
# Plausible ranges; outside them the input is refused as out of scope.
RANGES = {"tenure": (0, 120), "MonthlyCharges": (0, 300), "TotalCharges": (0, 40_000)}

READABLE = {
    "tenure": "tenure (months)", "MonthlyCharges": "monthly charges", "TotalCharges": "total charges",
}


class InvalidProfile(ValueError):
    """The input is not a customer profile this model can score."""


# --- Input -------------------------------------------------------------------

def _canonical(field: str, value) -> str:
    """Match a categorical value case-insensitively to the dataset's spelling."""
    text = str(value).strip()
    if field == "SeniorCitizen":
        text = {"yes": "1", "true": "1", "no": "0", "false": "0"}.get(text.lower(), text)
        text = text.split(".")[0]
    for allowed in CATEGORICAL[field]:
        if text.lower() == allowed.lower():
            return allowed
    raise InvalidProfile(f"`{field}` must be one of {CATEGORICAL[field]}, not {value!r}")


def _number(field: str, value) -> float:
    try:
        number = float(str(value).strip().replace(",", "."))
    except ValueError:
        raise InvalidProfile(f"`{field}` must be a number, not {value!r}") from None
    low, high = RANGES[field]
    if not (low <= number <= high) or math.isnan(number):
        raise InvalidProfile(f"`{field}` = {number} is outside the plausible range {low}-{high}")
    return number


def clean_profile(profile: dict) -> dict:
    """Validate one customer profile and put it in the dataset's spelling.

    TotalCharges may be missing (new customers): it is then tenure x MonthlyCharges.
    Unknown extra fields are ignored. Missing required fields raise InvalidProfile.
    """
    if not isinstance(profile, dict):
        raise InvalidProfile("the input must be a JSON object with the customer's fields")
    lookup = {k.strip().lower(): v for k, v in profile.items()}
    missing = [f for f in FIELDS if f.lower() not in lookup and f != "TotalCharges"]
    if missing:
        raise InvalidProfile(f"missing field(s): {', '.join(missing)}")
    clean = {}
    for field in CATEGORICAL:
        clean[field] = _canonical(field, lookup[field.lower()])
    clean["tenure"] = _number("tenure", lookup["tenure"])
    clean["MonthlyCharges"] = _number("MonthlyCharges", lookup["monthlycharges"])
    total = lookup.get("totalcharges")
    if total is None or str(total).strip() == "":
        clean["TotalCharges"] = round(clean["tenure"] * clean["MonthlyCharges"], 2)
    else:
        clean["TotalCharges"] = _number("TotalCharges", total)
    return clean


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype=str)
    df["TotalCharges"] = df["TotalCharges"].str.strip().replace("", np.nan)
    for c in NUMERIC + ["TotalCharges"]:
        df[c] = df[c].astype(float)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fixed 80/20 stratified split, stored in data/split.json so eval sets come from the test part."""
    if SPLIT_FILE.is_file():
        ids = json.loads(SPLIT_FILE.read_text())
        return df[df.customerID.isin(ids["train"])], df[df.customerID.isin(ids["test"])]
    train, test = train_test_split(df, test_size=0.2, stratify=df["churn"], random_state=SEED)
    SPLIT_FILE.write_text(json.dumps({"train": sorted(train.customerID), "test": sorted(test.customerID)}))
    return train, test


# --- Models ------------------------------------------------------------------

def make_logreg() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(categories=list(CATEGORICAL.values())), list(CATEGORICAL)),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=1.0, max_iter=2000))])


def make_boosting() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(categories=list(CATEGORICAL.values())), list(CATEGORICAL)),
    ])
    n_cat = len(CATEGORICAL)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_depth=4, early_stopping=True, random_state=SEED,
        categorical_features=[False] * len(NUMERIC) + [True] * n_cat,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def metrics(name: str, y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        "model": name, "n_test": len(y), "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
        "brier": brier_score_loss(y, p),
    }


def train() -> None:
    df = load_data()
    train_df, test_df = split(df)
    X_train, y_train = train_df[FIELDS], train_df["churn"]
    X_test, y_test = test_df[FIELDS], test_df["churn"]
    rows = [metrics("baseline: churn rate of the training set", y_test, np.full(len(y_test), y_train.mean()))]
    models = {"logistic regression": make_logreg(), "gradient boosting": make_boosting()}
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append(metrics(name, y_test, model.predict_proba(X_test)[:, 1]))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(METRICS_FILE, index=False)
    print(f"Train {len(train_df)}, test {len(test_df)} customers (churn rate {y_test.mean():.1%}).\n")
    print(table.to_string(index=False))
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": models["logistic regression"], "version": VERSION}, MODEL_FILE)
    print(f"\nSaved {MODEL_FILE.relative_to(ROOT)} and {METRICS_FILE.relative_to(ROOT)}.")


# --- Prediction --------------------------------------------------------------

_MODEL = None


def _model() -> Pipeline:
    global _MODEL
    if _MODEL is None:
        if not MODEL_FILE.is_file():
            raise SystemExit(f"{MODEL_FILE.relative_to(ROOT)} is missing: run `uv run python churn_model.py`.")
        _MODEL = joblib.load(MODEL_FILE)["model"]
    return _MODEL


def _factor_name(column: str, raw_value) -> str:
    """'cat__Contract_Two year' -> 'Contract = Two year'; 'num__tenure' -> 'tenure (months) = 3'."""
    kind, name = column.split("__", 1)
    if kind == "num":
        return f"{READABLE.get(name, name)} = {raw_value:g}"
    for field in CATEGORICAL:
        if name.startswith(field + "_"):
            return f"{field} = {name[len(field) + 1:]}"
    return name


def predict(profile: dict, top_k: int = 3) -> dict:
    """Churn probability and the top factors pushing it up and down (log-odds contributions).

    For logistic regression the log-odds are intercept + sum(coef_j * x_j), so each
    term is that feature's exact contribution for this customer. Every category has
    its own coefficient (no dropped reference level, L2 keeps them identified), so
    "Contract = Month-to-month" shows up as a factor; numbers are relative to the
    average customer.
    """
    model = _model()
    X = pd.DataFrame([profile])[FIELDS]
    p = float(model.predict_proba(X)[0, 1])
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    x = pre.transform(X)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contributions = clf.coef_[0] * x
    names = pre.get_feature_names_out()
    terms = []
    for column, value in zip(names, contributions):
        if value == 0:
            continue  # a category this customer does not have
        field = column.split("__", 1)[1]
        raw = profile.get(field) if column.startswith("num__") else None
        terms.append({"factor": _factor_name(column, raw), "effect": round(float(value), 3)})
    up = sorted((t for t in terms if t["effect"] > 0), key=lambda t: -t["effect"])[:top_k]
    down = sorted((t for t in terms if t["effect"] < 0), key=lambda t: t["effect"])[:top_k]
    return {
        "churn_probability": round(p, 4),
        "risk": "high" if p >= 0.6 else "medium" if p >= 0.4 else "low",
        "top_factors_up": up,
        "top_factors_down": down,
    }


if __name__ == "__main__":
    train()
